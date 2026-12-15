"""Central request scheduler.

One bounded queue per model. Every request (even one that could start
immediately) passes through the queue, so the active policy decides all
ordering and there is no fast path that bypasses it.

``acquire`` returns a worker that already holds a slot for the request
(``worker.assign`` has been called). Dispatch runs whenever something can
change the outcome: a request is enqueued, a worker frees a slot or changes
state, or the policy is switched.

Backpressure: when a model's queue (or the global queue) is full the
request is rejected immediately with ``503 queue_full`` and a ``Retry-After``
estimated from the observed service time, rather than accepting unbounded
work.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

from forge_core.config import SchedulerConfig
from forge_core.errors import DeadlineExceeded, Overloaded
from forge_core.scheduler.policies import RequestView, SchedulingPolicy, WorkerView, make_policy

log = logging.getLogger("forge.scheduler")


class SchedulableWorker(Protocol):
    worker_id: str
    max_concurrency: int
    rss_mb: float | None
    cpu_percent: float | None
    completed: int
    active: dict

    @property
    def has_capacity(self) -> bool: ...

    def assign(self, req_id: str, q: asyncio.Queue) -> None: ...

    def release(self, req_id: str) -> None: ...


@dataclass
class _Queued:
    view: RequestView
    channel: asyncio.Queue
    fut: asyncio.Future


@dataclass
class _ModelQueue:
    items: dict[str, _Queued] = field(default_factory=dict)
    ema_service_s: float | None = None
    dispatched: int = 0
    rejected: int = 0
    expired: int = 0
    total_wait_s: float = 0.0


class Scheduler:
    def __init__(self, cfg: SchedulerConfig, workers_for: Callable[[str], Sequence[SchedulableWorker]],
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.policy: SchedulingPolicy = make_policy(cfg.policy, cfg)
        self._workers_for = workers_for
        self._clock = clock
        self._seq = itertools.count()
        self.queues: dict[str, _ModelQueue] = {}

    # ------------------------------------------------------------------ policy
    def set_policy(self, name: str) -> None:
        self.policy = make_policy(name, self.cfg)  # raises ValueError for unknown names
        log.info("scheduling policy changed", extra={"policy": name})
        for model_id in list(self.queues):
            self.dispatch(model_id)

    # ------------------------------------------------------------------ accounting
    def queued(self, model_id: str | None = None) -> int:
        if model_id is not None:
            mq = self.queues.get(model_id)
            return len(mq.items) if mq else 0
        return sum(len(q.items) for q in self.queues.values())

    def record_service_time(self, model_id: str, seconds: float, alpha: float = 0.2) -> None:
        mq = self.queues.setdefault(model_id, _ModelQueue())
        mq.ema_service_s = seconds if mq.ema_service_s is None else alpha * seconds + (1 - alpha) * mq.ema_service_s

    def retry_after_s(self, model_id: str, capacity: int) -> float:
        mq = self.queues.get(model_id)
        service = mq.ema_service_s if mq and mq.ema_service_s is not None else 1.0
        backlog = self.queued(model_id) + 1
        return float(max(1, math.ceil(service * backlog / max(1, capacity))))

    # ------------------------------------------------------------------ acquire
    async def acquire(self, model_id: str, req_id: str, priority: int, deadline: float,
                      channel: asyncio.Queue) -> Any:
        """Wait (bounded by ``deadline``, monotonic seconds) for a worker slot."""
        mq = self.queues.setdefault(model_id, _ModelQueue())
        now = self._clock()
        q = _Queued(RequestView(req_id, next(self._seq), priority, now, deadline), channel,
                    asyncio.get_running_loop().create_future())
        mq.items[req_id] = q
        self.dispatch(model_id)
        # The bounds limit how many requests may *wait*; a request that was
        # dispatched immediately never counts against them.
        if not q.fut.done() and (len(mq.items) > self.cfg.max_queue_per_model
                                 or self.queued() > self.cfg.max_queue_total):
            mq.items.pop(req_id, None)
            q.fut.cancel()
            mq.rejected += 1
            capacity = sum(w.max_concurrency for w in self._workers_for(model_id))
            raise Overloaded(f"queue for model {model_id!r} is full ({len(mq.items)} waiting); retry later",
                             code="queue_full", retry_after_s=self.retry_after_s(model_id, capacity))
        try:
            done, _ = await asyncio.wait({q.fut}, timeout=max(0.0, deadline - self._clock()))
            if not done:
                mq.expired += 1
                raise DeadlineExceeded("request deadline expired while queued")
            return q.fut.result()  # a worker, or raises (e.g. model unloaded)
        except BaseException:
            mq.items.pop(req_id, None)
            if q.fut.done() and not q.fut.cancelled() and q.fut.exception() is None:
                q.fut.result().release(req_id)  # slot granted but abandoned before use
            elif not q.fut.done():
                q.fut.cancel()
            raise

    # ------------------------------------------------------------------ dispatch
    def dispatch(self, model_id: str) -> int:
        """Hand free worker slots to queued requests. Returns how many were dispatched."""
        mq = self.queues.get(model_id)
        if not mq or not mq.items:
            return 0
        now = self._clock()
        for req_id, q in list(mq.items.items()):  # drop requests that can no longer run
            if q.fut.done():
                mq.items.pop(req_id, None)
            elif q.view.deadline <= now:
                mq.items.pop(req_id, None)
                mq.expired += 1
                q.fut.set_exception(DeadlineExceeded("request deadline expired while queued"))
        n = 0
        workers = {w.worker_id: w for w in self._workers_for(model_id)}
        while mq.items:
            free = [w for w in workers.values() if w.has_capacity]
            if not free:
                break
            views = [WorkerView(w.worker_id, len(w.active), w.max_concurrency, w.rss_mb, w.cpu_percent, w.completed)
                     for w in free]
            req = self.policy.pick_request([q.view for q in mq.items.values()], now)
            if req is None:
                break
            wv = self.policy.pick_worker(req, views)
            if wv is None:
                break
            q = mq.items.pop(req.req_id)
            worker = workers[wv.worker_id]
            worker.assign(req.req_id, q.channel)
            q.fut.set_result(worker)
            mq.dispatched += 1
            mq.total_wait_s += now - req.enqueued_at
            n += 1
        return n

    def fail_all(self, model_id: str, exc: BaseException) -> None:
        mq = self.queues.get(model_id)
        if not mq:
            return
        for q in mq.items.values():
            if not q.fut.done():
                q.fut.set_exception(exc)
        mq.items.clear()

    # ------------------------------------------------------------------ inspection
    def snapshot(self, model_id: str) -> dict[str, Any]:
        mq = self.queues.get(model_id) or _ModelQueue()
        now = self._clock()
        by_prio: dict[int, int] = {}
        for q in mq.items.values():
            by_prio[q.view.priority] = by_prio.get(q.view.priority, 0) + 1
        return {
            "policy": self.policy.name,
            "waiting": len(mq.items),
            "waiting_by_priority": {str(k): v for k, v in sorted(by_prio.items(), reverse=True)},
            "oldest_wait_s": round(max((now - q.view.enqueued_at for q in mq.items.values()), default=0.0), 3),
            "max_queue": self.cfg.max_queue_per_model,
            "dispatched_total": mq.dispatched,
            "rejected_total": mq.rejected,
            "expired_total": mq.expired,
            "mean_queue_wait_s": round(mq.total_wait_s / mq.dispatched, 4) if mq.dispatched else None,
            "ema_service_s": round(mq.ema_service_s, 4) if mq.ema_service_s is not None else None,
        }
