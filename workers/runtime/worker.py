"""Inference worker process.

    python -m workers.runtime --worker-id ID --host 127.0.0.1 --port PORT

The auth token is read from the ``FORGE_WORKER_TOKEN`` environment variable
(not the command line, which other local users can list).

Lifecycle: connect -> hello -> wait for ``load`` -> serve ``generate`` /
``cancel`` -> exit on ``shutdown`` or when the control-plane connection
closes. Exiting on EOF means a crashed gateway never leaves orphan workers.

Blocking work (model load, token generation) runs in threads, so the event
loop keeps sending heartbeats while a model loads or generates.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import psutil

from backends.base import BackendError, GenerationOutcome, GenerationParams, InferenceBackend, Message
from workers.protocols.framing import PROTOCOL_VERSION, FrameSender, ProtocolError, read_frame

log = logging.getLogger("forge.worker")


def make_backend(name: str, options: dict[str, Any], torch_threads: int | None) -> InferenceBackend:
    if name == "pytorch":
        from backends.pytorch_backend.backend import PyTorchBackend
        return PyTorchBackend(torch_threads=torch_threads, **options)  # an unknown option fails the load
    if name == "fake":
        from backends.fake_backend import FakeBackend
        return FakeBackend(**options, allow_process_faults=True)
    raise ValueError(f"unknown backend {name!r}")


class WorkerRuntime:
    def __init__(self, worker_id: str, host: str, port: int, token: str, heartbeat_interval_s: float) -> None:
        self.worker_id, self.host, self.port, self.token = worker_id, host, port, token
        self.hb_interval = heartbeat_interval_s
        self.backend: InferenceBackend | None = None
        self.max_concurrency = 1
        self.pool: ThreadPoolExecutor | None = None
        self.active: dict[str, threading.Event] = {}
        self.proc = psutil.Process()
        self.proc.cpu_percent(None)  # prime the CPU counter
        self.sender: FrameSender | None = None
        self.shutting_down = False
        self._loading = False

    # ------------------------------------------------------------------ plumbing
    def send(self, msg: dict[str, Any]) -> None:
        if self.sender is not None:
            self.sender.send_nowait(msg)

    def send_threadsafe(self, loop: asyncio.AbstractEventLoop, msg: dict[str, Any]) -> None:
        try:
            loop.call_soon_threadsafe(self.send, msg)
        except RuntimeError:  # loop closed
            pass

    def rss_mb(self) -> float:
        return round(self.proc.memory_info().rss / 2**20, 1)

    async def heartbeat_loop(self) -> None:
        while True:
            self.send({"type": "heartbeat", "rss_mb": self.rss_mb(), "cpu_percent": self.proc.cpu_percent(None),
                       "active": len(self.active), "loaded": self.backend is not None and self.backend.info is not None})
            await asyncio.sleep(self.hb_interval)

    # ------------------------------------------------------------------ main loop
    async def run(self) -> int:
        reader, writer = await asyncio.open_connection(self.host, self.port)
        self.sender = FrameSender(writer)
        self.send({"type": "hello", "worker_id": self.worker_id, "pid": os.getpid(), "token": self.token,
                   "protocol_version": PROTOCOL_VERSION})
        hb = asyncio.create_task(self.heartbeat_loop())
        try:
            while not self.shutting_down:
                try:
                    msg = await read_frame(reader)
                except (asyncio.IncompleteReadError, ConnectionError, OSError):
                    log.warning("control plane connection lost; exiting")
                    return 2
                await self.dispatch(msg)
            return 0
        except ProtocolError as e:
            log.error("protocol error; exiting", extra={"error": str(e)})
            return 3
        finally:
            hb.cancel()
            for ev in self.active.values():
                ev.set()
            if self.pool is not None:
                self.pool.shutdown(wait=True, cancel_futures=True)
            if self.backend is not None:
                self.backend.unload()
            await self.sender.close()

    async def dispatch(self, msg: dict[str, Any]) -> None:
        t = msg["type"]
        if t == "load":
            asyncio.create_task(self.handle_load(msg))
        elif t == "generate":
            self.handle_generate(msg)
        elif t == "cancel":
            ev = self.active.get(msg.get("req_id", ""))
            if ev is not None:
                ev.set()
        elif t == "unload":
            await self.handle_unload()
        elif t == "shutdown":
            await self.handle_shutdown(float(msg.get("grace_s", 5.0)))
        else:
            log.warning("unknown message type", extra={"msg_type": t})

    # ------------------------------------------------------------------ handlers
    async def handle_load(self, msg: dict[str, Any]) -> None:
        if self._loading or (self.backend is not None and self.backend.info is not None):
            self.send({"type": "load_failed", "code": "already_loaded", "message": "worker already has a model"})
            return
        self._loading = True
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()
        try:
            self.max_concurrency = int(msg.get("max_concurrency", 1))
            backend = make_backend(msg["backend"], msg.get("backend_options") or {}, msg.get("torch_threads"))
            info = await loop.run_in_executor(None, backend.load, Path(msg["path"]))
            self.backend = backend
            self.pool = ThreadPoolExecutor(max_workers=self.max_concurrency, thread_name_prefix="gen")
            self.send({"type": "loaded", "load_s": round(time.perf_counter() - t0, 4), "rss_mb": self.rss_mb(),
                       "info": {"model_id": info.model_id, "version": info.version,
                                "architecture": info.architecture, "parameter_count": info.parameter_count,
                                "context_length": info.context_length, "checkpoint_bytes": info.checkpoint_bytes}})
        except Exception as e:  # report every load failure; the supervisor decides what to do
            code = getattr(e, "code", "model_load_failed")
            self.send({"type": "load_failed", "code": code, "message": str(e)})
        finally:
            self._loading = False

    def handle_generate(self, msg: dict[str, Any]) -> None:
        req_id = msg["req_id"]
        if self.backend is None or self.backend.info is None or self.pool is None:
            self.send({"type": "error", "req_id": req_id, "code": "model_not_loaded", "message": "no model loaded"})
            return
        if len(self.active) >= self.max_concurrency or req_id in self.active:
            self.send({"type": "error", "req_id": req_id, "code": "worker_busy", "message": "worker at capacity"})
            return
        cancel = threading.Event()
        self.active[req_id] = cancel
        loop = asyncio.get_running_loop()
        backend = self.backend
        p = msg.get("params") or {}
        try:
            messages = [Message(m["role"], m["content"]) for m in msg["messages"]]
            params = GenerationParams(max_tokens=int(p["max_tokens"]), temperature=float(p.get("temperature", 1.0)),
                                      top_p=float(p.get("top_p", 1.0)), top_k=int(p.get("top_k", 0)),
                                      seed=p.get("seed"))
        except (KeyError, TypeError, ValueError) as e:
            self.active.pop(req_id, None)
            self.send({"type": "error", "req_id": req_id, "code": "invalid_request", "message": f"bad generate: {e}"})
            return

        # Ids for the log lines only. Pool threads do not inherit contextvars, so they are passed explicitly.
        tr = msg.get("trace") or {}
        ids = {"request_id": tr.get("request_id") or req_id, "attempt": tr.get("attempt", 1)}
        if tr.get("correlation_id"):
            ids["correlation_id"] = tr["correlation_id"]

        def run() -> None:
            t0 = time.perf_counter()
            log.info("generation started", extra={"stage": "generating", **ids})
            try:
                prepared = backend.prepare_chat(messages, params.max_tokens)
                self.send_threadsafe(loop, {"type": "started", "req_id": req_id,
                                            "prompt_tokens": prepared.prompt_tokens})
                outcome = GenerationOutcome()
                for tok in backend.generate(prepared, params, cancel, outcome):
                    if tok.text:
                        self.send_threadsafe(loop, {"type": "token", "req_id": req_id, "text": tok.text})
                end = {"type": "done", "req_id": req_id, "finish_reason": outcome.finish_reason or "stop",
                       "prompt_tokens": prepared.prompt_tokens, "completion_tokens": outcome.completion_tokens}
                log.info("generation finished", extra={
                    "stage": "generated", **ids, "finish_reason": outcome.finish_reason or "stop",
                    "completion_tokens": outcome.completion_tokens, "generate_s": round(time.perf_counter() - t0, 4)})
            except BackendError as e:
                log.warning("generation rejected", extra={"stage": "generation_failed", **ids, "code": e.code})
                end = {"type": "error", "req_id": req_id, "code": e.code, "message": str(e)}
            except Exception as e:
                log.exception("generation failed", extra={"stage": "generation_failed", **ids})
                end = {"type": "error", "req_id": req_id, "code": "inference_error",
                       "message": f"{type(e).__name__}: {e}"}
            with contextlib.suppress(RuntimeError):  # loop closed
                loop.call_soon_threadsafe(self._finish, req_id, end)

        self.pool.submit(run)

    def _finish(self, req_id: str, end: dict[str, Any]) -> None:
        """Free the slot, then announce the end, in one event-loop step. In the other order the
        control plane can dispatch the next request before the slot is free, and have it refused."""
        self.active.pop(req_id, None)
        self.send(end)

    async def handle_unload(self) -> None:
        for ev in self.active.values():
            ev.set()
        if self.pool is not None:
            pool, self.pool = self.pool, None
            await asyncio.get_running_loop().run_in_executor(None, lambda: pool.shutdown(wait=True))
        if self.backend is not None:
            self.backend.unload()
            self.backend = None
        self.send({"type": "unloaded"})

    async def handle_shutdown(self, grace_s: float) -> None:
        """Let in-flight generations finish for up to ``grace_s``, then cancel them."""
        end = time.monotonic() + grace_s
        while self.active and time.monotonic() < end:
            await asyncio.sleep(0.05)
        for ev in self.active.values():
            ev.set()
        self.send({"type": "bye"})
        self.shutting_down = True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--heartbeat-interval", type=float, default=1.0)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    token = os.environ.pop("FORGE_WORKER_TOKEN", "")
    if not token:
        print("FORGE_WORKER_TOKEN is not set", file=sys.stderr)
        raise SystemExit(64)

    from observability.logging.jsonlog import configure_logging, set_process_worker_id
    configure_logging(args.log_level)
    set_process_worker_id(args.worker_id)
    rt = WorkerRuntime(args.worker_id, args.host, args.port, token, args.heartbeat_interval)
    code = asyncio.run(rt.run())
    log.info("worker exiting", extra={"exit_code": code})
    raise SystemExit(code)


if __name__ == "__main__":
    main()
