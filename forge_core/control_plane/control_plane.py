"""Control plane: model deployments on supervised worker processes.

Implements the gateway's ``Executor`` interface plus administrative
operations (load / unload / inspect).

Request lifecycle (each stage is logged with the request id):

    route (ModelRouter)  ->  admit (AdmissionController + ResourceMonitor)
    ->  queue + schedule (Scheduler, pluggable policy)  ->  dispatch to worker
    ->  stream tokens  ->  record completion / failure  ->  release slot

Capacity accounting: a worker slot is released only when the worker reports
``done``/``error`` or the worker is declared dead, never merely because the
client went away. On early exit the control plane sends ``cancel`` and the
worker's terminal message frees the slot.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable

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
from forge_core.reliability.circuit_breaker import CircuitBreaker
from forge_core.resource_manager.admission import AdmissionController
from forge_core.resource_manager.monitor import ResourceMonitor
from forge_core.router.router import ModelRouter
from forge_core.scheduler.policies import POLICY_NAMES
from forge_core.scheduler.scheduler import Scheduler
from observability.logging.jsonlog import correlation_id_var
from models.registry.registry import ModelInvalid, ModelNotRegistered, ModelRecord, ModelRegistry, RegistryError
from workers.supervisor.state import SERVING, WorkerState
from workers.supervisor.supervisor import Supervisor, WorkerHandle

log = logging.getLogger("forge.control_plane")
S = WorkerState

# Failures that say the serving infrastructure is unhealthy (count towards the circuit breaker).
INFRA_FAILURES = frozenset({"worker_failed", "worker_unavailable", "worker_timeout", "worker_busy",
                            "model_not_loaded", "inference_error", "backend_error"})
# Failures worth re-dispatching to another worker, provided nothing reached the client yet.
# "inference_error"/"backend_error" are excluded: a backend error is likely to repeat on any worker.
RETRYABLE = frozenset({"worker_failed", "worker_unavailable", "worker_timeout", "worker_busy", "model_not_loaded"})


@dataclass
class Deployment:
    model_id: str
    version: str
    record: ModelRecord
    spec: ServedModel
    workers: list[WorkerHandle] = field(default_factory=list)
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)  # signalled on worker changes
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
        self.sup = Supervisor(cfg.workers, self._on_worker_change, log_level=cfg.log_level,
                              on_loaded=self._on_worker_loaded)
        self.on_model_loaded: Callable[[str, str, float], None] | None = None  # (model, version, load seconds)
        self.deployments: dict[str, Deployment] = {}
        self.monitor = ResourceMonitor(cfg.resources)
        self.admission = AdmissionController(cfg.admission)
        self.scheduler = Scheduler(cfg.scheduler, self._workers_for)
        self.router = ModelRouter(lambda: self.deployments, lambda m: bool(self.registry.list(m)),
                                  cfg.routing.aliases)
        self._admin_lock = asyncio.Lock()
        self._stopping = False
        self._bg: set[asyncio.Task] = set()
        self.startup_errors: dict[str, str] = {}  # configured models whose initial load was rejected
        self.breakers: dict[str, CircuitBreaker] = {}
        self.rel_stats: dict[str, dict[str, int]] = {}
        self.staging: dict[str, Deployment] = {}  # new versions being started by replace_model
        self.replacements: dict[str, dict[str, Any]] = {}  # last replacement result per model

    def _workers_for(self, model_id: str) -> list[WorkerHandle]:
        dep = self.deployments.get(model_id)
        return dep.workers if dep is not None and not dep.unloading else []

    def _dep_of(self, h: WorkerHandle) -> Deployment | None:
        for d in itertools.chain(self.deployments.values(), self.staging.values()):
            if any(w is h for w in d.workers):
                return d
        return None

    def in_flight(self) -> int:
        # All workers, including ones draining after a version swap.
        running = sum(len(h.active) for h in self.sup.handles.values())
        return running + self.scheduler.queued()

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        await self.monitor.start()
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
                    # Kept so /ready and /admin/models say *why* a configured model is absent.
                    self.startup_errors[spec.id] = f"{e.code}: {e.message}"
                    log.error("initial model load rejected", extra={"model": spec.id, "error": e.message,
                                                                    "code": e.code})

    async def stop(self) -> None:
        self._stopping = True
        for dep in list(self.deployments.values()):
            self.scheduler.fail_all(dep.model_id, ServiceUnavailable("gateway is shutting down"))
            await self._notify(dep)
        await asyncio.gather(*(self.unload_model(m, wait=True) for m in list(self.deployments)),
                             return_exceptions=True)
        await self.sup.close()
        await self.monitor.stop()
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
        for model_id, err in self.startup_errors.items():
            if model_id not in self.deployments:
                out.append(ModelStatus(model_id, "failed", None, err, {}))
        return out

    # ------------------------------------------------------------------ notifications
    def _on_worker_loaded(self, h: WorkerHandle) -> None:
        if self.on_model_loaded is not None and h.load_s is not None:
            self.on_model_loaded(h.model_id, h.version, h.load_s)

    def _on_worker_change(self, h: WorkerHandle) -> None:
        loop = asyncio.get_running_loop()
        # Deferred: this callback can fire inside Scheduler.dispatch (via worker.assign); never re-enter it.
        loop.call_soon(self.scheduler.dispatch, h.model_id)
        dep = self._dep_of(h)  # by membership: during a swap two deployments share the model id
        if dep is None:
            return
        if dep.ready_after_s is None and h.state in SERVING:
            dep.ready_after_s = round(time.monotonic() - dep.load_started, 3)
        t = loop.create_task(self._notify(dep))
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
                    raise Conflict(f"{model_id!r} is deployed at version {dep.version}; use "
                                   f"POST /admin/models/{model_id}/replace to switch to {rec.version} without "
                                   f"downtime", code="version_conflict")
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
            observed = [h.rss_mb for h in self.sup.handles.values() if h.rss_mb]
            est = self.admission.check_load(self.monitor.snapshot(), n, observed)
            log.info("model load admitted", extra={"model": model_id, "workers": n, "worker_estimate_mb": est})
            load_msg = self._load_msg(rec, spec)
            dep = Deployment(model_id, rec.version, rec, spec)
            self.deployments[model_id] = dep
            self.startup_errors.pop(model_id, None)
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
                self.scheduler.fail_all(model_id, ServiceUnavailable(f"model {model_id!r} is being unloaded"))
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

    async def replace_model(self, model_id: str, version: str, replicas: int | None = None,
                            timeout_s: float | None = None) -> dict[str, Any]:
        """Blue/green version swap with no unavailability window.

        1. Start the new version's workers *beside* the old ones (not routable yet).
        2. Wait until every new worker is READY. On failure or timeout the new workers
           are stopped and the old version keeps serving, untouched.
        3. Atomically switch the model's deployment. Queued and new requests go to the
           new version from this point; requests already running on old workers finish
           there (drain), then the old workers are stopped.
        """
        if self._stopping:
            raise ServiceUnavailable("control plane is shutting down")
        async with self._admin_lock:
            if model_id in self.staging:
                raise Conflict(f"a replacement of {model_id!r} is already in progress",
                               code="replacement_in_progress", retry_after_s=5.0)
            old = self.deployments.get(model_id)
            if old is None or old.unloading or not old.live():
                raise Conflict(f"{model_id!r} is not deployed; use load instead", code="model_not_deployed")
            rec = self._resolve(model_id, version)
            if rec.version == old.version:
                return {"result": "already_deployed", **old.describe()}
            try:
                self.registry.reverify(rec)
            except ModelInvalid as e:
                raise Conflict(str(e), code="model_invalid") from e
            spec = self._spec_for(model_id)
            n = replicas if replicas is not None else len(old.workers)
            in_use = sum(1 for h in self.sup.handles.values() if h.state != S.STOPPED)
            if in_use + n > self.cfg.workers.max_workers:
                raise Conflict(f"replacement needs {n} more worker(s) running beside the current ones, which "
                               f"would exceed workers.max_workers={self.cfg.workers.max_workers} ({in_use} in use)",
                               code="worker_limit")
            observed = [h.rss_mb for h in old.workers if h.rss_mb]
            self.admission.check_load(self.monitor.snapshot(), n, observed)
            load_msg = self._load_msg(rec, spec)
            new = Deployment(model_id, rec.version, rec, spec)
            self.staging[model_id] = new
            for wid in self._free_worker_ids(model_id, n):
                new.workers.append(self.sup.create(wid, model_id, rec.version, load_msg, spec.max_concurrency))
            log.info("model replacement started", extra={"model": model_id, "from_version": old.version,
                                                         "to_version": rec.version, "replicas": n})
        t0 = time.monotonic()
        timeout = timeout_s or self.cfg.workers.startup_timeout_s + 5
        failure: str | None = None
        cancelled = False
        try:
            async with new.cond:
                await asyncio.wait_for(new.cond.wait_for(
                    lambda: all(w.state in SERVING for w in new.workers) or not new.live()
                    or any(w.state == S.STOPPED and w.task is not None and w.task.done() for w in new.workers)),
                    timeout)
            if not all(w.state in SERVING for w in new.workers):
                errs = "; ".join(f"{w}: {e}" for w, e in new.describe()["errors"].items())
                failure = f"new version failed to start: {errs or 'worker stopped'}"
        except TimeoutError:
            failure = f"new version was not ready within {timeout:.0f}s"
        except asyncio.CancelledError:
            failure, cancelled = "replacement was cancelled", True

        async with self._admin_lock:
            self.staging.pop(model_id, None)
            if failure is None and (self.deployments.get(model_id) is not old or old.unloading):
                failure = "the model was unloaded while the new version was starting"
            if failure is not None:
                rollback = asyncio.gather(*(self.sup.stop_worker(w, drain=False) for w in new.workers),
                                          return_exceptions=True)
            else:
                # The switch: one assignment on the event loop, no await in between.
                self.deployments[model_id] = new
                old.unloading = True
                old.unload_task = asyncio.get_running_loop().create_task(self._do_unload(old, drain=True))
                self.breaker(model_id).reset()  # the new version starts with a clean record
        if failure is not None:
            await rollback
            for w in new.workers:
                self.sup.remove(w)
            log.error("model replacement failed; previous version keeps serving",
                      extra={"model": model_id, "from_version": old.version, "to_version": rec.version,
                             "error": failure})
            self.replacements[model_id] = {"result": "failed", "from_version": old.version,
                                           "to_version": rec.version, "error": failure}
            if cancelled:
                raise asyncio.CancelledError()
            raise ServiceUnavailable(f"replacement of {model_id!r} by version {rec.version} failed; version "
                                     f"{old.version} is still serving: {failure}", code="model_replace_failed")
        self.scheduler.dispatch(model_id)  # queued requests can start on the new workers right away
        switch_s = round(time.monotonic() - t0, 3)
        log.info("model replaced", extra={"model": model_id, "from_version": old.version, "to_version": new.version,
                                          "switch_after_s": switch_s})
        result = {"result": "replaced", "from_version": old.version, "to_version": new.version,
                  "ready_after_s": switch_s, **new.describe()}
        self.replacements[model_id] = {k: result[k] for k in ("result", "from_version", "to_version", "ready_after_s")}
        return result

    def _free_worker_ids(self, model_id: str, n: int) -> list[str]:
        ids: list[str] = []
        for i in itertools.count():
            wid = f"{model_id}-{i}"
            if wid not in self.sup.handles:
                ids.append(wid)
                if len(ids) == n:
                    return ids
        raise AssertionError("unreachable")

    def _load_msg(self, rec: ModelRecord, spec: ServedModel) -> dict[str, Any]:
        options = ({"device": spec.device, **spec.backend_options} if spec.backend == "pytorch"
                   else dict(spec.backend_options))
        return {"model_id": rec.model_id, "version": rec.version, "path": str(self.registry.path_of(rec)),
                "backend": spec.backend, "backend_options": options, "torch_threads": spec.torch_threads,
                "max_concurrency": spec.max_concurrency}

    # ------------------------------------------------------------------ inspection
    def workers_snapshot(self) -> list[dict[str, Any]]:
        return [h.snapshot() for h in self.sup.handles.values()]

    def queue_snapshot(self) -> list[dict[str, Any]]:
        out = []
        for dep in self.deployments.values():
            serving = [w for w in dep.workers if w.state in SERVING]
            out.append({
                "model_id": dep.model_id, "state": dep.state,
                "active": sum(len(w.active) for w in dep.workers),
                "capacity": sum(w.max_concurrency for w in serving),
                **self.scheduler.snapshot(dep.model_id),
                "circuit": self.breaker(dep.model_id).snapshot(),
                "reliability": dict(self._rstats(dep.model_id)),
            })
        return out

    def scheduler_snapshot(self) -> dict[str, Any]:
        return {"policy": self.scheduler.policy.name, "available_policies": list(POLICY_NAMES),
                "max_queue_per_model": self.cfg.scheduler.max_queue_per_model,
                "max_queue_total": self.cfg.scheduler.max_queue_total,
                "queued_total": self.scheduler.queued()}

    def set_policy(self, name: str) -> dict[str, Any]:
        try:
            self.scheduler.set_policy(name)
        except ValueError as e:
            raise InvalidRequest(str(e)) from e
        return self.scheduler_snapshot()

    def resources_snapshot(self) -> dict[str, Any]:
        snap = self.monitor.snapshot()
        workers = [{"worker_id": h.worker_id, "state": h.state.value, "pid": h.pid, "rss_mb": h.rss_mb,
                    "cpu_percent": h.cpu_percent, "active_requests": len(h.active)}
                   for h in self.sup.handles.values()]
        return {
            "system": snap.to_dict(),
            "workers": workers,
            "totals": {
                "workers": sum(1 for h in self.sup.handles.values() if h.state != S.STOPPED),
                "workers_rss_mb": round(sum(h.rss_mb or 0 for h in self.sup.handles.values()), 1),
                "active_requests": sum(len(h.active) for h in self.sup.handles.values()),
                "queued_requests": self.scheduler.queued(),
                "models_loaded": sum(1 for d in self.deployments.values() if d.serving()),
                "models_loading": sum(1 for d in self.deployments.values() if d.state == "loading"),
            },
            "admission": {"enabled": self.cfg.admission.enabled,
                          "thresholds": self.cfg.admission.model_dump(),
                          "admitted_total": self.admission.stats.admitted,
                          "rejected_total": dict(self.admission.stats.rejected)},
        }

    def models_snapshot(self) -> list[dict[str, Any]]:
        out = []
        for rec in self.registry.list():
            dep = self.deployments.get(rec.model_id)
            staged = self.staging.get(rec.model_id)
            if dep is not None and dep.version == rec.version:
                runtime = dep.describe()
            elif staged is not None and staged.version == rec.version:
                runtime = {**staged.describe(), "state": "staging"}
            else:
                runtime = {"state": "not_loaded"}
            entry = {**rec.summary(), "runtime": runtime}
            last = self.replacements.get(rec.model_id)
            if last is not None and rec.version in (last["from_version"], last["to_version"]):
                entry["last_replacement"] = last
            out.append(entry)
        return out

    # ------------------------------------------------------------------ reliability
    def breaker(self, model_id: str) -> CircuitBreaker:
        b = self.breakers.get(model_id)
        if b is None:
            b = self.breakers[model_id] = CircuitBreaker(model_id, self.cfg.reliability.circuit_breaker)
        return b

    def _rstats(self, model_id: str) -> dict[str, int]:
        return self.rel_stats.setdefault(model_id, {"retries_total": 0, "retry_successes_total": 0,
                                                    "worker_timeouts_total": 0, "cancel_recycles_total": 0})

    def _watch_cancel(self, worker: WorkerHandle, wire_id: str, model_id: str) -> None:
        """After a cancel, make sure the worker actually frees the slot; recycle it if not."""
        t = asyncio.get_running_loop().create_task(self._cancel_watchdog(worker, wire_id, model_id))
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    async def _cancel_watchdog(self, worker: WorkerHandle, wire_id: str, model_id: str) -> None:
        incarnation = worker.incarnation
        end = time.monotonic() + self.cfg.reliability.cancel_grace_s
        while time.monotonic() < end:
            if wire_id not in worker.active or worker.incarnation != incarnation:
                return
            await asyncio.sleep(0.05)
        if wire_id in worker.active and worker.incarnation == incarnation:
            reason = f"request {wire_id} still running {self.cfg.reliability.cancel_grace_s}s after cancel"
            if self.sup.recycle(worker, reason):
                self._rstats(model_id)["cancel_recycles_total"] += 1

    # ------------------------------------------------------------------ execution
    async def stream(self, req: ExecRequest) -> AsyncIterator[ExecEvent]:
        if self._stopping:
            raise ServiceUnavailable("gateway is shutting down")
        # 1. model selection
        route = self.router.route(req.model, req.params.max_tokens)
        log.info("request routed", extra={"stage": "routed", "model": route.model_id, "version": route.version, "rule": route.rule,
                                          "priority": req.priority})
        # 2. circuit breaker: fail fast while the model is failing repeatedly
        breaker = self.breaker(route.model_id)
        probe = breaker.before_request()
        recorded = False
        try:
            # 3. admission control
            in_flight = self.in_flight()
            self.admission.check_request(self.monitor.snapshot(), in_flight)
            log.info("request admitted", extra={"stage": "admitted", "model": route.model_id, "in_flight": in_flight})
            async with contextlib.aclosing(self._execute(req, route.model_id)) as events:
                async for ev in events:
                    if isinstance(ev, Finished):
                        # Record before yielding: consumers may stop reading at Finished, which
                        # closes this generator at the yield and would skip any code after the loop.
                        breaker.on_success(probe)
                        recorded = True
                    yield ev
        except ForgeError as e:
            if e.code in INFRA_FAILURES:
                breaker.on_failure(probe, e.code)
                recorded = True
            raise
        finally:
            if not recorded:  # client error, deadline, cancellation, rejection: says nothing about health
                breaker.on_neutral(probe)

    async def _execute(self, req: ExecRequest, model_id: str) -> AsyncIterator[ExecEvent]:
        """Schedule and run ``req``, retrying on another worker only while nothing has been
        produced for the client. Once a token has been yielded the request is never retried:
        a retry would restart the generation, not continue it."""
        loop = asyncio.get_running_loop()
        rel = self.cfg.reliability
        stats = self._rstats(model_id)
        # Durations use perf_counter: the loop clock (monotonic) ticks every ~15.6 ms on Windows.
        t0 = time.perf_counter()
        yielded = False
        attempt = 0
        while True:
            # Each attempt has its own id on the wire, so a late message from an abandoned
            # attempt can never be mistaken for output of the retry.
            wire_id = req.request_id if attempt == 0 else f"{req.request_id}.{attempt}"
            q: asyncio.Queue = asyncio.Queue()
            log.info("request queued", extra={"stage": "queued", "model": model_id, "attempt": attempt + 1,
                                              "queue_depth": self.scheduler.queued(model_id)})
            worker: WorkerHandle = await self.scheduler.acquire(model_id, wire_id, req.priority, req.deadline, q)
            queue_wait = time.perf_counter() - t0
            exec_start = time.perf_counter()
            log.info("request scheduled", extra={"stage": "scheduled", "model": model_id,
                                                 "worker_id": worker.worker_id, "attempt": attempt + 1,
                                                 "policy": self.scheduler.policy.name,
                                                 "queue_wait_s": round(queue_wait, 4)})
            terminal = False
            prompt_tokens = 0
            try:
                sent = worker.send({
                    "type": "generate", "req_id": wire_id,
                    "trace": {"request_id": req.request_id, "correlation_id": correlation_id_var.get(),
                              "attempt": attempt + 1},
                    "messages": [{"role": m.role, "content": m.content} for m in req.messages],
                    "params": {"max_tokens": req.params.max_tokens, "temperature": req.params.temperature,
                               "top_p": req.params.top_p, "top_k": req.params.top_k, "seed": req.params.seed},
                })
                if not sent:
                    terminal = True
                    worker.release(wire_id)
                    raise ServiceUnavailable(f"worker {worker.worker_id} is not connected", code="worker_unavailable")
                while True:
                    remaining = req.deadline - loop.time()
                    if remaining <= 0:
                        raise DeadlineExceeded("request deadline exceeded during generation")
                    wait = min(remaining, rel.stall_timeout_s)
                    try:
                        kind, msg = await asyncio.wait_for(q.get(), timeout=wait)
                    except TimeoutError:
                        if wait < remaining:
                            stats["worker_timeouts_total"] += 1
                            raise ServiceUnavailable(
                                f"worker {worker.worker_id} produced nothing for {rel.stall_timeout_s}s",
                                code="worker_timeout") from None
                        raise DeadlineExceeded("request deadline exceeded during generation") from None
                    if kind == "started":
                        prompt_tokens = int(msg["prompt_tokens"])
                    elif kind == "token":
                        if not yielded:
                            yielded = True
                            yield Started(prompt_tokens, queue_wait, exec_start, attempt + 1, worker.worker_id)
                        yield TokenText(msg["text"])
                    elif kind == "done":
                        terminal = True
                        exec_s = time.perf_counter() - exec_start
                        self.scheduler.record_service_time(model_id, exec_s)
                        log.info("request completed on worker", extra={
                            "stage": "completed", "worker_id": worker.worker_id, "finish_reason": msg.get("finish_reason"),
                            "completion_tokens": msg.get("completion_tokens"), "exec_s": round(exec_s, 4),
                            "attempt": attempt + 1})
                        if attempt:
                            stats["retry_successes_total"] += 1
                        if not yielded:
                            yielded = True
                            yield Started(int(msg.get("prompt_tokens", prompt_tokens)), queue_wait, exec_start,
                                          attempt + 1, worker.worker_id)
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
            except ForgeError as e:
                if (not yielded and e.code in RETRYABLE and attempt < rel.max_retries
                        and req.deadline - loop.time() > 0):
                    attempt += 1
                    stats["retries_total"] += 1
                    log.warning("retrying request on another worker (nothing was sent to the client)",
                                extra={"stage": "retry", "model": model_id, "worker_id": worker.worker_id,
                                       "error_code": e.code,
                                       "attempt": attempt + 1})
                    continue  # the finally below runs first (cancel + watchdog if needed)
                raise
            finally:
                if not terminal:
                    worker.send({"type": "cancel", "req_id": wire_id})
                    self._watch_cancel(worker, wire_id, model_id)
