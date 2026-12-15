"""In-process executor (Milestone 2).

Each served model gets a backend instance, a concurrency semaphore, a
bounded count of waiting requests and a dedicated thread pool. Generation
runs in a pool thread; tokens cross into the event loop through an
``asyncio.Queue``. Closing the event stream (client disconnect, deadline)
sets a ``threading.Event`` that the backend polls between tokens; the
concurrency slot is released only when the generation thread has actually
returned, so capacity accounting never over-commits.

Limitation: all models share one process and torch's global thread count.
Process isolation arrives with worker processes in Milestone 3.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable

from backends.base import (
    BackendError,
    BackendModelInfo,
    ContextLengthExceeded,
    GenerationOutcome,
    InferenceBackend,
    ModelLoadError,
)
from forge_core.config import ForgeConfig, ServedModel
from forge_core.errors import DeadlineExceeded, ForgeError, InvalidRequest, NotFound, Overloaded, ServiceUnavailable
from forge_core.execution.base import ExecEvent, ExecRequest, Finished, ModelStatus, Started, TokenText
from models.registry.artifact import ArtifactError, artifact_dir

log = logging.getLogger("forge.executor")

BackendFactory = Callable[[ServedModel], InferenceBackend]


def default_backend_factory(spec: ServedModel) -> InferenceBackend:
    if spec.backend == "pytorch":
        from backends.pytorch_backend.backend import PyTorchBackend
        return PyTorchBackend(**{"device": spec.device, "torch_threads": spec.torch_threads, **spec.backend_options})
    raise ValueError(f"unknown backend {spec.backend!r}")


@dataclass
class _Slot:
    spec: ServedModel
    backend: InferenceBackend
    sem: asyncio.Semaphore
    pool: ThreadPoolExecutor
    max_waiting: int
    info: BackendModelInfo | None = None
    error: str | None = None
    waiting: int = 0
    running: int = 0
    active_cancels: set[threading.Event] = field(default_factory=set)


class LocalExecutor:
    def __init__(self, cfg: ForgeConfig, backend_factory: BackendFactory = default_backend_factory) -> None:
        self._cfg = cfg
        self._factory = backend_factory
        self._slots: dict[str, _Slot] = {}
        self._stopping = False

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        for spec in self._cfg.models:
            slot = _Slot(
                spec=spec, backend=self._factory(spec), sem=asyncio.Semaphore(spec.max_concurrency),
                pool=ThreadPoolExecutor(max_workers=spec.max_concurrency, thread_name_prefix=f"gen-{spec.id}"),
                max_waiting=self._cfg.gateway.max_waiting_per_model,
            )
            self._slots[spec.id] = slot
            try:
                if spec.version is None:
                    raise ModelLoadError("in_process mode requires an explicit model version")
                path = artifact_dir(self._cfg.checkpoint_root, spec.id, spec.version)
                slot.info = await loop.run_in_executor(slot.pool, slot.backend.load, path)
                log.info("model loaded", extra={"model": spec.id, "version": spec.version})
            except (ModelLoadError, ArtifactError, OSError) as e:
                slot.error = str(e)
                log.error("model load failed", extra={"model": spec.id, "error": str(e)})

    async def stop(self) -> None:
        self._stopping = True
        for slot in self._slots.values():
            for ev in list(slot.active_cancels):
                ev.set()
            slot.pool.shutdown(wait=True, cancel_futures=True)
            slot.backend.unload()

    def ready(self) -> bool:
        return bool(self._slots) and not self._stopping and all(s.info is not None for s in self._slots.values())

    def models(self) -> list[ModelStatus]:
        out = []
        for mid, s in self._slots.items():
            state = "loaded" if s.info else ("failed" if s.error else "not_loaded")
            out.append(ModelStatus(mid, state, s.info, s.error,
                                   {"running": s.running, "waiting": s.waiting,
                                    "max_concurrency": s.spec.max_concurrency}))
        return out

    async def stream(self, req: ExecRequest) -> AsyncIterator[ExecEvent]:
        slot = self._slots.get(req.model)
        if slot is None:
            raise NotFound(f"model {req.model!r} does not exist", code="model_not_found")
        if slot.info is None or self._stopping:
            raise ServiceUnavailable(f"model {req.model!r} is not available")
        loop = asyncio.get_running_loop()
        t_enqueued = loop.time()

        # --- admission: bounded wait for a concurrency slot
        if slot.sem.locked() and slot.waiting >= slot.max_waiting:
            raise Overloaded(f"model {req.model!r} is at capacity; retry later", retry_after_s=1.0)
        slot.waiting += 1
        try:
            await asyncio.wait_for(slot.sem.acquire(), timeout=max(0.0, req.deadline - loop.time()))
        except TimeoutError:
            raise DeadlineExceeded("request deadline expired while waiting for capacity") from None
        finally:
            slot.waiting -= 1
        queue_wait = loop.time() - t_enqueued

        cancel = threading.Event()
        q: asyncio.Queue[tuple[str, object]] = asyncio.Queue()

        def put(item: tuple[str, object]) -> None:
            try:
                loop.call_soon_threadsafe(q.put_nowait, item)
            except RuntimeError:  # loop closed during shutdown
                pass

        backend = slot.backend

        def run() -> None:
            try:
                prepared = backend.prepare_chat(req.messages, req.params.max_tokens)
                put(("started", prepared.prompt_tokens))
                outcome = GenerationOutcome()
                for tok in backend.generate(prepared, req.params, cancel, outcome):
                    if tok.text:
                        put(("token", tok.text))
                put(("done", (outcome, prepared.prompt_tokens)))
            except BaseException as e:  # reported to the consumer, never swallowed
                put(("error", e))

        slot.running += 1
        slot.active_cancels.add(cancel)
        fut = loop.run_in_executor(slot.pool, run)

        def release(_: object) -> None:
            slot.running -= 1
            slot.active_cancels.discard(cancel)
            slot.sem.release()

        fut.add_done_callback(release)
        try:
            while True:
                remaining = req.deadline - loop.time()
                if remaining <= 0:
                    raise DeadlineExceeded("request deadline exceeded during generation")
                try:
                    kind, val = await asyncio.wait_for(q.get(), timeout=remaining)
                except TimeoutError:
                    raise DeadlineExceeded("request deadline exceeded during generation") from None
                if kind == "started":
                    yield Started(prompt_tokens=val, queue_wait_s=queue_wait)  # type: ignore[arg-type]
                elif kind == "token":
                    yield TokenText(val)  # type: ignore[arg-type]
                elif kind == "done":
                    outcome, ptoks = val  # type: ignore[misc]
                    yield Finished(outcome.finish_reason or "stop", ptoks, outcome.completion_tokens)
                    return
                else:
                    raise _map_backend_error(val)  # type: ignore[arg-type]
        finally:
            cancel.set()  # no-op if finished; stops the thread on disconnect/deadline


def _map_backend_error(e: BaseException) -> ForgeError:
    if isinstance(e, ForgeError):
        return e
    if isinstance(e, ContextLengthExceeded):
        return InvalidRequest(str(e), code=e.code)
    if isinstance(e, ModelLoadError):
        return ServiceUnavailable(str(e))
    if isinstance(e, BackendError):
        return ForgeError(str(e), code=e.code)
    log.exception("unexpected inference error", exc_info=e)
    return ForgeError("inference failed", code="inference_error")
