"""Control plane: model deployments on supervised worker processes.

Implements the gateway's ``Executor`` interface plus administrative
operations (load / unload / inspect).

Request flow (Milestone 3): the model's deployment picks the least-loaded
worker with a free slot; if none is free the request waits in a bounded,
FIFO-woken wait list until a slot frees, the deadline passes or the model is
unloaded. Milestone 4 replaces this with the pluggable scheduler.

Capacity accounting: a worker slot is released only when the worker reports
``done``/``error`` or the worker is declared dead, never merely because the
client went away. On early exit the control plane sends ``cancel`` and the
worker's terminal message frees the slot.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from backends.base import BackendModelInfo
from forge_core.config import ForgeConfig, ServedModel
from forge_core.errors import (
    Conflict,
    DeadlineExceeded,
    ForgeError,
    InvalidRequest,
    NotFound,
    Overloaded,
    ServiceUnavailable,
)
from forge_core.execution.base import ExecEvent, ExecRequest, Finished, ModelStatus, Started, TokenText
from models.registry.registry import ModelInvalid, ModelNotRegistered, ModelRecord, ModelRegistry, RegistryError
from workers.supervisor.state import SERVING, WorkerState
from workers.supervisor.supervisor import Supervisor, WorkerHandle

log = logging.getLogger("forge.control_plane")
S = WorkerState


@dataclass
class Deployment:
    model_id: str
    version: str
    record: ModelRecord
    spec: ServedModel
    workers: list[WorkerHandle] = field(default_factory=list)
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)
    waiting: dict[str, float] = field(default_factory=dict)  # req_id -> enqueue time (monotonic)
    unloading: bool = False
    unload_task: asyncio.Task | None = None
    created_at: float = field(default_factory=time.time)
    load_started: float = field(default_factory=time.monotonic)
    ready_after_s: float | None = None

    def live(self) -> bool:
        # A just-created worker is still STOPPED until its lifecycle task first runs;
        # a running lifecycle task means the worker is (re)starting, so it counts as live.
        return any(w.state != S.STOPPED or (w.task is not None and not w.task.done()) for w in self.workers)

    def serving(self) -> bool:
        return any(w.state in SERVING for w in self.workers)

    def pick(self) -> WorkerHandle | None:
        """Least-loaded worker with a free slot; ties broken by worker id."""
        free = [w for w in self.workers if w.has_capacity]
        return min(free, key=lambda w: (len(w.active), w.worker_id)) if free else None

    @property
    def state(self) -> str:
        if self.unloading:
            return "unloading"
        states = [w.state for w in self.workers]
        if states and all(s in SERVING for s in states):
            return "ready"
        if any(s in SERVING for s in states):
            return "degraded"
        if self.live():
            return "loading"
        return "failed"

    def describe(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id, "version": self.version, "state": self.state,
            "replicas": len(self.workers),
            "workers": {w.worker_id: w.state.value for w in self.workers},
            "ready_after_s": self.ready_after_s,
            "errors": {w.worker_id: w.last_error for w in self.workers if w.last_error},
        }


def _map_worker_error(code: str, message: str) -> ForgeError:
    if code in ("context_length_exceeded", "invalid_request"):
        return InvalidRequest(message, code=code)
    if code in ("model_not_loaded", "worker_busy"):
        return ServiceUnavailable(message, code=code)
    return ForgeError(message or "inference failed", code=code or "inference_error")


class ControlPlane:
    def __init__(self, cfg: ForgeConfig, registry: ModelRegistry | None = None) -> None:
        self.cfg = cfg
        self.registry = registry or ModelRegistry(cfg.registry.db_path, cfg.checkpoint_root)
        self.sup = Supervisor(cfg.workers, self._on_worker_change, log_level=cfg.log_level)
        self.deployments: dict[str, Deployment] = {}
        self._admin_lock = asyncio.Lock()
        self._stopping = False
        self._bg: set[asyncio.Task] = set()

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        await self.sup.start()
        if self.cfg.registry.auto_register:
            for spec in self.cfg.models:
                if spec.version is None:
                    continue
                try:
                    rec, created = self.registry.register(spec.id, spec.version)
                    if created:
                        log.info("model registered", extra={"model": spec.id, "version": spec.version})
                except RegistryError as e:
                    log.error("auto-registration failed", extra={"model": spec.id, "error": str(e)})
        for spec in self.cfg.models:
            if spec.replicas > 0:
                try:
                    await self.load_model(spec.id, spec.version)
                except ForgeError as e:
                    log.error("initial model load rejected", extra={"model": spec.id, "error": e.message})

    async def stop(self) -> None:
        self._stopping = True
        for dep in list(self.deployments.values()):
            await self._notify(dep)
        await asyncio.gather(*(self.unload_model(m, wait=True) for m in list(self.deployments)),
                             return_exceptions=True)
        await self.sup.close()
        self.registry.close()

    def ready(self) -> bool:
        if self._stopping:
            return False
        wanted = [s.id for s in self.cfg.models if s.replicas > 0]
        return bool(wanted) and all(m in self.deployments and self.deployments[m].serving() for m in wanted)

    def models(self) -> list[ModelStatus]:
        out = []
        for dep in self.deployments.values():
            r = dep.record
            info = BackendModelInfo(r.model_id, r.version, r.architecture, r.parameter_count, r.context_length,
                                    r.checkpoint_bytes)
            state = "loaded" if dep.serving() and not dep.unloading else dep.state
            out.append(ModelStatus(dep.model_id, state, info if state == "loaded" else None, None,
                                   dep.describe()))
        return out

    # ------------------------------------------------------------------ notifications
    def _on_worker_change(self, h: WorkerHandle) -> None:
        dep = self.deployments.get(h.model_id)
        if dep is None:
            return
        if dep.ready_after_s is None and h.state in SERVING:
            dep.ready_after_s = round(time.monotonic() - dep.load_started, 3)
        t = asyncio.get_running_loop().create_task(self._notify(dep))
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    @staticmethod
    async def _notify(dep: Deployment) -> None:
        async with dep.cond:
            dep.cond.notify_all()

    # ------------------------------------------------------------------ admin
    def _spec_for(self, model_id: str) -> ServedModel:
        for s in self.cfg.models:
            if s.id == model_id:
                return s
        return ServedModel(id=model_id)

    def _resolve(self, model_id: str, version: str | None) -> ModelRecord:
        try:
            return self.registry.resolve(model_id, version)
        except ModelNotRegistered as e:
            raise NotFound(str(e), code="model_not_found") from e
        except ModelInvalid as e:
            raise Conflict(str(e), code="model_invalid") from e

    async def load_model(self, model_id: str, version: str | None = None, replicas: int | None = None,
                         wait: bool = False, timeout_s: float | None = None) -> dict[str, Any]:
        """Idempotent: loading an already loaded/loading version returns its current state."""
        if self._stopping:
            raise ServiceUnavailable("control plane is shutting down")
        async with self._admin_lock:
            spec = self._spec_for(model_id)
            rec = self._resolve(model_id, version or spec.version)
            dep = self.deployments.get(model_id)
            if dep is not None and dep.unloading:
                raise Conflict(f"model {model_id!r} is unloading; retry shortly", code="unload_in_progress",
                               retry_after_s=1.0)
            if dep is not None and dep.live():
                if dep.version != rec.version:
                    raise Conflict(f"{model_id!r} is deployed at version {dep.version}; unload it before "
                                   f"loading {rec.version}", code="version_conflict")
                result = "already_loaded" if dep.serving() else "loading"
                return {"result": result, **dep.describe()}
            try:
                self.registry.reverify(rec)
            except ModelInvalid as e:
                raise Conflict(str(e), code="model_invalid") from e
            n = replicas if replicas is not None else max(1, spec.replicas)
            in_use = sum(1 for h in self.sup.handles.values() if h.state != S.STOPPED)
            if in_use + n > self.cfg.workers.max_workers:
                raise Conflict(f"loading {n} worker(s) would exceed workers.max_workers="
                               f"{self.cfg.workers.max_workers} ({in_use} in use)", code="worker_limit")
            options = ({"device": spec.device, **spec.backend_options} if spec.backend == "pytorch"
                       else dict(spec.backend_options))
            load_msg = {"model_id": rec.model_id, "version": rec.version, "path": str(self.registry.path_of(rec)),
                        "backend": spec.backend, "backend_options": options, "torch_threads": spec.torch_threads,
                        "max_concurrency": spec.max_concurrency}
            dep = Deployment(model_id, rec.version, rec, spec)
            self.deployments[model_id] = dep
            for i in range(n):
                dep.workers.append(self.sup.create(f"{model_id}-{i}", model_id, rec.version, load_msg,
                                                   spec.max_concurrency))
            log.info("model deployment started", extra={"model": model_id, "version": rec.version, "replicas": n})
        if wait:
            await self._wait_loaded(dep, timeout_s or self.cfg.workers.startup_timeout_s + 5)
        return {"result": "loaded" if dep.serving() else "loading", **dep.describe()}

    async def _wait_loaded(self, dep: Deployment, timeout_s: float) -> None:
        try:
            async with dep.cond:
                await asyncio.wait_for(dep.cond.wait_for(lambda: dep.serving() or not dep.live()), timeout_s)
        except TimeoutError:
            raise DeadlineExceeded(f"model {dep.model_id!r} did not become ready within {timeout_s}s") from None
        if not dep.serving():
            errs = "; ".join(f"{w}: {e}" for w, e in dep.describe()["errors"].items())
            raise ServiceUnavailable(f"model {dep.model_id!r} failed to load: {errs}", code="model_load_failed")

    async def unload_model(self, model_id: str, wait: bool = False, drain: bool = True) -> dict[str, Any]:
        """Idempotent: unloading a model that is not loaded succeeds with ``not_loaded``."""
        async with self._admin_lock:
            dep = self.deployments.get(model_id)
            if dep is None:
                return {"result": "not_loaded", "model_id": model_id}
            if dep.unload_task is None:
                dep.unloading = True
                dep.unload_task = asyncio.get_running_loop().create_task(self._do_unload(dep, drain))
                result = "unloading"
            else:
                result = "already_unloading"
        await self._notify(dep)  # waiting requests fail fast
        if wait:
            await asyncio.shield(dep.unload_task)
            return {"result": "unloaded", "model_id": model_id, "version": dep.version}
        return {"result": result, **dep.describe()}

    async def _do_unload(self, dep: Deployment, drain: bool) -> None:
        t0 = time.monotonic()
        await asyncio.gather(*(self.sup.stop_worker(w, drain=drain) for w in dep.workers), return_exceptions=True)
        for w in dep.workers:
            self.sup.remove(w)
        if self.deployments.get(dep.model_id) is dep:
            del self.deployments[dep.model_id]
        log.info("model unloaded", extra={"model": dep.model_id, "version": dep.version,
                                          "duration_s": round(time.monotonic() - t0, 3)})

    # ------------------------------------------------------------------ inspection
    def workers_snapshot(self) -> list[dict[str, Any]]:
        return [h.snapshot() for h in self.sup.handles.values()]

    def queue_snapshot(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        out = []
        for dep in self.deployments.values():
            serving = [w for w in dep.workers if w.state in SERVING]
            out.append({
                "model_id": dep.model_id, "state": dep.state,
                "waiting": len(dep.waiting), "max_waiting": self.cfg.gateway.max_waiting_per_model,
                "oldest_wait_s": round(now - min(dep.waiting.values()), 3) if dep.waiting else 0.0,
                "active": sum(len(w.active) for w in dep.workers),
                "capacity": sum(w.max_concurrency for w in serving),
            })
        return out

    def models_snapshot(self) -> list[dict[str, Any]]:
        out = []
        for rec in self.registry.list():
            dep = self.deployments.get(rec.model_id)
            runtime = dep.describe() if dep is not None and dep.version == rec.version else {"state": "not_loaded"}
            out.append({**rec.summary(), "runtime": runtime})
        return out

    # ------------------------------------------------------------------ execution
    async def stream(self, req: ExecRequest) -> AsyncIterator[ExecEvent]:
        dep = self.deployments.get(req.model)
        if dep is None:
            if any(m.model_id == req.model for m in self.registry.list(req.model)):
                raise ServiceUnavailable(f"model {req.model!r} is registered but not loaded", code="model_not_loaded")
            raise NotFound(f"model {req.model!r} does not exist", code="model_not_found")
        if dep.unloading or not dep.live() or self._stopping:
            raise ServiceUnavailable(f"model {req.model!r} is not available")
        loop = asyncio.get_running_loop()
        t0 = loop.time()

        worker = dep.pick() if not dep.waiting else None  # do not overtake requests already waiting
        if worker is None:
            if len(dep.waiting) >= self.cfg.gateway.max_waiting_per_model:
                raise Overloaded(f"model {req.model!r} is at capacity; retry later", retry_after_s=1.0)
            dep.waiting[req.request_id] = time.monotonic()
            try:
                async with dep.cond:
                    await asyncio.wait_for(
                        dep.cond.wait_for(lambda: dep.pick() is not None or dep.unloading or not dep.live()
                                          or self._stopping),
                        timeout=max(0.0, req.deadline - loop.time()))
                    worker = dep.pick()
                    if worker is not None:
                        worker.assign(req.request_id, q := asyncio.Queue())
            except TimeoutError:
                raise DeadlineExceeded("request deadline expired while waiting for a worker") from None
            finally:
                dep.waiting.pop(req.request_id, None)
            if worker is None:
                raise ServiceUnavailable(f"model {req.model!r} became unavailable while the request waited")
        else:
            worker.assign(req.request_id, q := asyncio.Queue())
        queue_wait = loop.time() - t0

        sent = worker.send({
            "type": "generate", "req_id": req.request_id,
            "messages": [{"role": m.role, "content": m.content} for m in req.messages],
            "params": {"max_tokens": req.params.max_tokens, "temperature": req.params.temperature,
                       "top_p": req.params.top_p, "top_k": req.params.top_k, "seed": req.params.seed},
        })
        if not sent:
            worker.release(req.request_id)
            raise ServiceUnavailable(f"worker {worker.worker_id} is not connected", code="worker_unavailable")

        terminal = False
        try:
            while True:
                remaining = req.deadline - loop.time()
                if remaining <= 0:
                    raise DeadlineExceeded("request deadline exceeded during generation")
                try:
                    kind, msg = await asyncio.wait_for(q.get(), timeout=remaining)
                except TimeoutError:
                    raise DeadlineExceeded("request deadline exceeded during generation") from None
                if kind == "started":
                    yield Started(prompt_tokens=int(msg["prompt_tokens"]), queue_wait_s=queue_wait)
                elif kind == "token":
                    yield TokenText(msg["text"])
                elif kind == "done":
                    terminal = True
                    yield Finished(msg.get("finish_reason") or "stop", int(msg.get("prompt_tokens", 0)),
                                   int(msg.get("completion_tokens", 0)))
                    return
                elif kind == "error":
                    terminal = True
                    raise _map_worker_error(msg.get("code", ""), msg.get("message", ""))
                else:  # "lost": worker died; its slots were already cleared
                    terminal = True
                    raise ServiceUnavailable(f"worker {worker.worker_id} failed during the request: "
                                             f"{msg.get('message')}", code="worker_failed")
        finally:
            if not terminal:
                worker.send({"type": "cancel", "req_id": req.request_id})
