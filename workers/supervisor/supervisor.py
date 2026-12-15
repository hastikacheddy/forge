"""Worker supervision: process launch, registration, readiness, heartbeats,
failure detection, restart with backoff, graceful drain and shutdown.

Each ``WorkerHandle`` is driven by one lifecycle task::

    STOPPED -> STARTING --hello+loaded--> READY <-> BUSY
                  |                         |
                  | timeout / exit          | exit / EOF / missed heartbeats
                  v                         v
              UNHEALTHY --(policy allows, after backoff)--> STARTING
                  |
                  +--(restart budget spent)--> STOPPED
    READY/BUSY --stop(drain)--> DRAINING --> STOPPED

A load failure reported by the worker (e.g. invalid checkpoint) is treated as
deterministic: the worker goes to STOPPED without restarting.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import secrets
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from forge_core.config import REPO_ROOT, WorkersConfig
from workers.protocols.framing import PROTOCOL_VERSION, FrameSender, ProtocolError, read_frame
from workers.supervisor.state import SERVING, RestartPolicy, StateMachine, WorkerState

log = logging.getLogger("forge.supervisor")
S = WorkerState

# Environment variables a worker must not inherit (least privilege).
_STRIP_ENV = ("FORGE_API_KEYS", "FORGE_ADMIN_API_KEYS")


class LoadFailed(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class _StopRequested(Exception):
    pass


class _Failure(Exception):
    pass


@dataclass
class WorkerHandle:
    worker_id: str
    model_id: str
    version: str
    load_msg: dict[str, Any]
    max_concurrency: int
    policy: RestartPolicy
    on_change: Callable[["WorkerHandle"], None]
    sm: StateMachine = field(init=False)
    token: str = ""
    proc: subprocess.Popen | None = None
    pid: int | None = None
    sender: FrameSender | None = None
    active: dict[str, asyncio.Queue] = field(default_factory=dict)
    incarnation: int = 0
    restarts: int = 0
    completed: int = 0
    last_heartbeat: float = 0.0
    rss_mb: float | None = None
    cpu_percent: float | None = None
    load_s: float | None = None
    ready_at: float | None = None
    last_error: str | None = None
    last_exit_code: int | None = None
    drain_on_stop: bool = True
    recycle_reason: str | None = None  # set by Supervisor.recycle; the monitor kills and restarts the worker
    stop_requested: asyncio.Event = field(default_factory=asyncio.Event)
    conn_lost: asyncio.Event = field(default_factory=asyncio.Event)
    hello_fut: asyncio.Future | None = None
    loaded_fut: asyncio.Future | None = None
    task: asyncio.Task | None = None
    reader_task: asyncio.Task | None = None
    _busy_acc: float = 0.0  # slot-seconds spent on requests up to _busy_since
    _busy_since: float = field(default_factory=time.perf_counter)

    def __post_init__(self) -> None:
        self.sm = StateMachine(on_transition=self._transitioned)

    # ------------------------------------------------------------------ state
    @property
    def state(self) -> WorkerState:
        return self.sm.state

    def _transitioned(self, frm: WorkerState, to: WorkerState, reason: str) -> None:
        log.info("worker state change", extra={"worker_id": self.worker_id, "model": self.model_id,
                                               "from": frm.value, "to": to.value, "reason": reason})
        self.on_change(self)

    def transition(self, to: WorkerState, reason: str = "") -> None:
        if self.sm.state != to:
            self.sm.transition(to, reason)

    @property
    def has_capacity(self) -> bool:
        return self.state == S.READY and len(self.active) < self.max_concurrency

    # ------------------------------------------------------------------ requests
    def busy_slot_seconds(self) -> float:
        """Integral of the number of occupied slots over time (basis for utilisation)."""
        return self._busy_acc + len(self.active) * (time.perf_counter() - self._busy_since)

    def _account_busy(self) -> None:  # call before every change of ``active``
        self._busy_acc, self._busy_since = self.busy_slot_seconds(), time.perf_counter()

    def send(self, msg: dict[str, Any]) -> bool:
        return self.sender is not None and self.sender.send_nowait(msg)

    def assign(self, req_id: str, q: asyncio.Queue) -> None:
        if not self.has_capacity:
            raise RuntimeError(f"worker {self.worker_id} has no capacity")
        self._account_busy()
        self.active[req_id] = q
        if len(self.active) >= self.max_concurrency:
            self.transition(S.BUSY, "at capacity")

    def release(self, req_id: str) -> None:
        self._account_busy()
        if self.active.pop(req_id, None) is None:
            return
        log.info("worker slot released", extra={"stage": "released", "request_id": req_id.partition(".")[0],
                                                "worker_id": self.worker_id, "model": self.model_id})
        if self.state == S.BUSY and len(self.active) < self.max_concurrency:
            self.transition(S.READY, "capacity freed")
        else:
            self.on_change(self)

    def fail_all(self, reason: str) -> None:
        for q in self.active.values():
            q.put_nowait(("lost", {"message": reason}))
        self._account_busy()
        self.active.clear()

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        return {
            "worker_id": self.worker_id, "model_id": self.model_id, "version": self.version,
            "state": self.state.value, "pid": self.pid, "incarnation": self.incarnation,
            "restarts": self.restarts, "active_requests": len(self.active), "completed_requests": self.completed,
            "max_concurrency": self.max_concurrency,
            "last_heartbeat_age_s": round(now - self.last_heartbeat, 3) if self.last_heartbeat else None,
            "rss_mb": self.rss_mb, "cpu_percent": self.cpu_percent, "load_s": self.load_s,
            "uptime_s": round(now - self.ready_at, 1) if self.ready_at and self.state in SERVING else None,
            "last_error": self.last_error, "last_exit_code": self.last_exit_code,
            "recent_transitions": [
                {"at": t, "from": f, "to": to, "reason": r} for t, f, to, r in list(self.sm.history)[-5:]
            ],
        }


class Supervisor:
    def __init__(self, cfg: WorkersConfig, on_change: Callable[[WorkerHandle], None], *,
                 python: str = sys.executable, cwd: Path = REPO_ROOT, log_level: str = "INFO",
                 on_loaded: Callable[[WorkerHandle], None] | None = None) -> None:
        self.cfg = cfg
        self._on_loaded = on_loaded
        self._on_change = on_change
        self.python, self.cwd, self.log_level = python, cwd, log_level
        self.handles: dict[str, WorkerHandle] = {}
        self._server: asyncio.base_events.Server | None = None
        self.port: int | None = None

    # ------------------------------------------------------------------ server
    async def start(self) -> None:
        self.cfg.log_dir.mkdir(parents=True, exist_ok=True)
        self._server = await asyncio.start_server(self._on_connect, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        log.info("supervisor listening", extra={"port": self.port})

    async def close(self) -> None:
        await asyncio.gather(*(self.stop_worker(h, drain=True) for h in list(self.handles.values())),
                             return_exceptions=True)
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _on_connect(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        handle: WorkerHandle | None = None
        try:
            hello = await asyncio.wait_for(read_frame(reader), timeout=10)
            h = self.handles.get(str(hello.get("worker_id")))
            ok = (hello.get("type") == "hello" and h is not None and h.state == S.STARTING
                  and hello.get("protocol_version") == PROTOCOL_VERSION
                  and h.hello_fut is not None and not h.hello_fut.done()
                  and hmac.compare_digest(str(hello.get("token", "")).encode(), h.token.encode()))
            if not ok:
                log.warning("rejected worker connection", extra={"claimed_worker_id": hello.get("worker_id")})
                writer.close()
                return
            handle = h
            assert handle is not None and handle.hello_fut is not None
            handle.sender = FrameSender(writer)
            handle.pid = int(hello["pid"])
            handle.last_heartbeat = time.monotonic()
            handle.hello_fut.set_result(hello)
            while True:
                msg = await read_frame(reader)
                self._on_message(handle, msg)
        except (asyncio.IncompleteReadError, ConnectionError, OSError, TimeoutError, ProtocolError) as e:
            if handle is not None:
                log.info("worker connection closed", extra={"worker_id": handle.worker_id, "error": repr(e)})
        finally:
            if handle is not None:
                handle.conn_lost.set()
            else:
                writer.close()

    def _on_message(self, h: WorkerHandle, msg: dict[str, Any]) -> None:
        t = msg["type"]
        h.last_heartbeat = time.monotonic()
        if t == "heartbeat":
            h.rss_mb, h.cpu_percent = msg.get("rss_mb"), msg.get("cpu_percent")
        elif t == "loaded":
            h.load_s, h.rss_mb = msg.get("load_s"), msg.get("rss_mb")
            if h.loaded_fut is not None and not h.loaded_fut.done():
                h.loaded_fut.set_result(msg)
        elif t == "load_failed":
            if h.loaded_fut is not None and not h.loaded_fut.done():
                h.loaded_fut.set_exception(LoadFailed(msg.get("code", "model_load_failed"), msg.get("message", "")))
        elif t in ("started", "token", "done", "error"):
            req_id = msg.get("req_id", "")
            q = h.active.get(req_id)
            if q is not None:
                q.put_nowait((t, msg))
            if t in ("done", "error"):
                if t == "done":
                    h.completed += 1
                h.release(req_id)
        elif t in ("bye", "unloaded"):
            pass
        else:
            log.warning("unknown worker message", extra={"worker_id": h.worker_id, "msg_type": t})

    # ------------------------------------------------------------------ public API
    def create(self, worker_id: str, model_id: str, version: str, load_msg: dict[str, Any],
               max_concurrency: int) -> WorkerHandle:
        if worker_id in self.handles and self.handles[worker_id].state != S.STOPPED:
            raise RuntimeError(f"worker {worker_id} already exists")
        h = WorkerHandle(worker_id=worker_id, model_id=model_id, version=version, load_msg=load_msg,
                         max_concurrency=max_concurrency, policy=RestartPolicy(self.cfg.restart),
                         on_change=self._on_change)
        self.handles[worker_id] = h
        h.task = asyncio.get_running_loop().create_task(self._lifecycle(h), name=f"lifecycle-{worker_id}")
        return h

    async def stop_worker(self, h: WorkerHandle, drain: bool = True) -> None:
        h.drain_on_stop = drain
        h.stop_requested.set()
        if h.task is not None:
            await asyncio.shield(h.task)

    def recycle(self, h: WorkerHandle, reason: str) -> bool:
        """Kill and restart a serving worker that is alive but misbehaving (e.g. it never
        finished a cancelled request). Counts against its restart budget like a crash.
        Returns False if the worker is not serving (nothing to do)."""
        if h.state not in SERVING or h.stop_requested.is_set() or h.recycle_reason is not None:
            return False
        log.warning("recycling worker", extra={"worker_id": h.worker_id, "reason": reason})
        h.recycle_reason = reason
        return True

    def remove(self, h: WorkerHandle) -> None:
        if h.state == S.STOPPED and self.handles.get(h.worker_id) is h:
            del self.handles[h.worker_id]

    # ------------------------------------------------------------------ lifecycle
    async def _lifecycle(self, h: WorkerHandle) -> None:
        try:
            while True:
                outcome = await self._run_incarnation(h)
                if outcome == "stopped":
                    break
                if outcome == "load_failed":
                    h.transition(S.STOPPED, f"load failed: {h.last_error}")
                    break
                h.policy.record_failure()
                if h.stop_requested.is_set():
                    h.transition(S.STOPPED, "stop requested after failure")
                    break
                if not h.policy.allow_restart():
                    h.transition(S.STOPPED, f"restart budget exhausted ({h.policy.recent_failures()} failures "
                                            f"in {self.cfg.restart.window_s:.0f}s)")
                    break
                delay = h.policy.backoff_s()
                log.info("restarting worker", extra={"worker_id": h.worker_id, "backoff_s": delay})
                try:
                    await asyncio.wait_for(h.stop_requested.wait(), timeout=delay)
                    h.transition(S.STOPPED, "stop requested during backoff")
                    break
                except TimeoutError:
                    pass
                h.restarts += 1
        except Exception:
            log.exception("worker lifecycle crashed", extra={"worker_id": h.worker_id})
            await self._kill(h)
            h.fail_all("supervisor error")
            if h.sm.can(S.STOPPED):
                h.transition(S.STOPPED, "supervisor error")

    def _launch(self, h: WorkerHandle) -> None:
        env = {k: v for k, v in os.environ.items() if k not in _STRIP_ENV}
        env["FORGE_WORKER_TOKEN"] = h.token
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [self.python, "-m", "workers.runtime", "--worker-id", h.worker_id, "--host", "127.0.0.1",
               "--port", str(self.port), "--heartbeat-interval", str(self.cfg.heartbeat_interval_s),
               "--log-level", self.log_level]
        kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            # Own process group: a console Ctrl+C reaches the gateway only, which then drains workers.
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        with open(self.cfg.log_dir / f"{h.worker_id}.log", "ab") as logf:
            h.proc = subprocess.Popen(cmd, cwd=str(self.cwd), env=env, stdin=subprocess.DEVNULL,
                                      stdout=logf, stderr=subprocess.STDOUT, **kwargs)
        h.pid = h.proc.pid

    async def _await_startup(self, h: WorkerHandle, fut: asyncio.Future, deadline: float) -> Any:
        loop = asyncio.get_running_loop()
        while True:
            if fut.done():
                return fut.result()
            if h.stop_requested.is_set():
                raise _StopRequested()
            code = h.proc.poll() if h.proc else None
            if code is not None:
                h.last_exit_code = code
                raise _Failure(f"process exited during startup with code {code}")
            if h.conn_lost.is_set() and h.hello_fut is not None and h.hello_fut.done():
                raise _Failure("connection lost during startup")
            if loop.time() > deadline:
                raise _Failure(f"startup timeout after {self.cfg.startup_timeout_s}s")
            await asyncio.wait({fut}, timeout=0.05)

    async def _run_incarnation(self, h: WorkerHandle) -> str:
        loop = asyncio.get_running_loop()
        h.incarnation += 1
        h.token = secrets.token_urlsafe(32)
        h.hello_fut, h.loaded_fut = loop.create_future(), loop.create_future()
        h.conn_lost = asyncio.Event()
        h.sender, h.pid, h.rss_mb, h.cpu_percent, h.ready_at = None, None, None, None, None
        h.transition(S.STARTING, f"incarnation {h.incarnation}")
        try:
            self._launch(h)
        except OSError as e:
            h.last_error = f"failed to launch worker: {e}"
            h.transition(S.UNHEALTHY, h.last_error)
            return "failed"

        deadline = loop.time() + self.cfg.startup_timeout_s
        try:
            await self._await_startup(h, h.hello_fut, deadline)
            h.send({"type": "load", **h.load_msg})
            await self._await_startup(h, h.loaded_fut, deadline)
        except _StopRequested:
            await self._shutdown_process(h, grace_s=0)
            h.transition(S.STOPPED, "stop requested during startup")
            return "stopped"
        except LoadFailed as e:
            h.last_error = f"{e.code}: {e}"
            h.transition(S.UNHEALTHY, h.last_error)
            await self._shutdown_process(h, grace_s=1)
            return "load_failed"
        except _Failure as e:
            h.last_error = str(e)
            h.transition(S.UNHEALTHY, h.last_error)
            await self._kill(h)
            return "failed"

        if self._on_loaded is not None:
            self._on_loaded(h)
        h.ready_at = time.monotonic()
        h.transition(S.READY, f"model loaded in {h.load_s}s")
        reason = await self._monitor(h)
        if reason is None:  # stop requested
            await self._graceful_stop(h)
            return "stopped"
        h.last_error = reason
        h.transition(S.UNHEALTHY, reason)
        h.fail_all(f"worker failed: {reason}")
        await self._kill(h)
        return "failed"

    async def _monitor(self, h: WorkerHandle) -> str | None:
        """Return None when a stop is requested, else the failure reason."""
        while True:
            if h.stop_requested.is_set():
                return None
            if h.recycle_reason is not None:
                reason, h.recycle_reason = h.recycle_reason, None
                return f"recycled: {reason}"
            code = h.proc.poll() if h.proc else None
            if code is not None:
                h.last_exit_code = code
                return f"process exited unexpectedly with code {code}"
            if h.conn_lost.is_set():
                await asyncio.sleep(0.2)  # give the process a moment so the exit code is reported
                code = h.proc.poll() if h.proc else None
                h.last_exit_code = code
                return "control connection lost" + (f" (exit code {code})" if code is not None else "")
            age = time.monotonic() - h.last_heartbeat
            if age > self.cfg.heartbeat_timeout_s:
                return f"no heartbeat for {age:.1f}s"
            try:
                await asyncio.wait_for(h.stop_requested.wait(), timeout=0.1)
            except TimeoutError:
                pass

    async def _graceful_stop(self, h: WorkerHandle) -> None:
        if h.drain_on_stop:
            h.transition(S.DRAINING, "stop requested")
            end = time.monotonic() + self.cfg.drain_timeout_s
            while h.active and time.monotonic() < end and h.proc and h.proc.poll() is None:
                await asyncio.sleep(0.05)
        else:
            h.transition(S.DRAINING, "stop requested (no drain)")
            for req_id in list(h.active):
                h.send({"type": "cancel", "req_id": req_id})
        await self._shutdown_process(h, grace_s=self.cfg.shutdown_grace_s if h.drain_on_stop else 1.0)
        h.fail_all("worker stopped")
        h.transition(S.STOPPED, "shutdown complete")

    async def _shutdown_process(self, h: WorkerHandle, grace_s: float) -> None:
        """Ask the worker to exit; kill it if it has not exited after the grace period."""
        if h.proc is None:
            return
        if h.proc.poll() is None and h.send({"type": "shutdown", "grace_s": grace_s}):
            end = time.monotonic() + grace_s + 2.0
            while h.proc.poll() is None and time.monotonic() < end:
                await asyncio.sleep(0.05)
        await self._kill(h)

    async def _kill(self, h: WorkerHandle) -> None:
        if h.proc is not None and h.proc.poll() is None:
            h.proc.kill()
            await asyncio.get_running_loop().run_in_executor(None, h.proc.wait, 10)
        if h.proc is not None:
            h.last_exit_code = h.proc.poll()
        if h.sender is not None:
            await h.sender.close(flush_timeout=0.5)
            h.sender = None
