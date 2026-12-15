"""Scheduling policies.

A policy makes two independent decisions, both deterministic for a given
input (ties are broken by enqueue sequence / worker id, never randomly):

* ``pick_request``: which queued request should run next;
* ``pick_worker``: which worker (all have a free slot) should run it.

Policies see read-only views, so they are pure functions of their inputs
and can be unit-tested without processes or an event loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from forge_core.config import SchedulerConfig


@dataclass(frozen=True)
class RequestView:
    req_id: str
    seq: int  # global enqueue order (monotonic)
    priority: int  # 0 (lowest) .. 9 (highest)
    enqueued_at: float  # monotonic seconds
    deadline: float  # monotonic seconds


@dataclass(frozen=True)
class WorkerView:
    worker_id: str
    active: int
    max_concurrency: int
    rss_mb: float | None
    cpu_percent: float | None
    completed: int


class SchedulingPolicy(Protocol):
    name: str

    def pick_request(self, queue: Sequence[RequestView], now: float) -> RequestView | None: ...

    def pick_worker(self, req: RequestView, free: Sequence[WorkerView]) -> WorkerView | None: ...


def _oldest(queue: Sequence[RequestView]) -> RequestView | None:
    return min(queue, key=lambda r: r.seq) if queue else None


def _load(w: WorkerView) -> float:
    return w.active / w.max_concurrency


class FifoPolicy:
    """Oldest request first; workers taken in fixed id order (no load awareness)."""

    name = "fifo"

    def pick_request(self, queue: Sequence[RequestView], now: float) -> RequestView | None:
        return _oldest(queue)

    def pick_worker(self, req: RequestView, free: Sequence[WorkerView]) -> WorkerView | None:
        return min(free, key=lambda w: w.worker_id) if free else None


class LeastLoadedPolicy:
    """Oldest request first; worker with the lowest active/capacity ratio,
    then the one that has completed fewest requests (spreads work evenly)."""

    name = "least_loaded"

    def pick_request(self, queue: Sequence[RequestView], now: float) -> RequestView | None:
        return _oldest(queue)

    def pick_worker(self, req: RequestView, free: Sequence[WorkerView]) -> WorkerView | None:
        return min(free, key=lambda w: (_load(w), w.completed, w.worker_id)) if free else None


class ResourceAwarePolicy:
    """Oldest request first; worker chosen by a weighted score of its own
    telemetry (heartbeat CPU %, RSS) plus its slot load. Workers over the
    configured RSS / CPU ceilings are avoided while any other worker is free.
    Workers that have not reported telemetry yet are scored as idle.

    score = load_weight·(active/capacity) + cpu_weight·(cpu%/100) + memory_weight·(rss / rss_ceiling)
    """

    name = "resource_aware"

    def __init__(self, cfg: SchedulerConfig) -> None:
        r = cfg.resource_aware
        self.w_load, self.w_cpu, self.w_mem = r.load_weight, r.cpu_weight, r.memory_weight
        self.rss_ceiling, self.cpu_ceiling = r.worker_rss_ceiling_mb, r.worker_cpu_ceiling_percent

    def score(self, w: WorkerView) -> float:
        cpu = (w.cpu_percent or 0.0) / 100.0
        mem = (w.rss_mb or 0.0) / self.rss_ceiling
        return self.w_load * _load(w) + self.w_cpu * cpu + self.w_mem * mem

    def _over(self, w: WorkerView) -> bool:
        return (w.rss_mb or 0.0) > self.rss_ceiling or (w.cpu_percent or 0.0) > self.cpu_ceiling

    def pick_request(self, queue: Sequence[RequestView], now: float) -> RequestView | None:
        return _oldest(queue)

    def pick_worker(self, req: RequestView, free: Sequence[WorkerView]) -> WorkerView | None:
        if not free:
            return None
        healthy = [w for w in free if not self._over(w)] or list(free)
        return min(healthy, key=lambda w: (self.score(w), w.worker_id))


class PriorityPolicy:
    """Highest effective priority first, FIFO within a priority.

    Aging prevents starvation: effective priority = priority + waited / aging_s
    (when aging_s > 0). Worker choice is least-loaded.
    """

    name = "priority"

    def __init__(self, cfg: SchedulerConfig) -> None:
        self.aging_s = cfg.priority.aging_s
        self._ll = LeastLoadedPolicy()

    def effective(self, r: RequestView, now: float) -> float:
        aged = (now - r.enqueued_at) / self.aging_s if self.aging_s > 0 else 0.0
        return r.priority + aged

    def pick_request(self, queue: Sequence[RequestView], now: float) -> RequestView | None:
        return min(queue, key=lambda r: (-self.effective(r, now), r.seq)) if queue else None

    def pick_worker(self, req: RequestView, free: Sequence[WorkerView]) -> WorkerView | None:
        return self._ll.pick_worker(req, free)


POLICY_NAMES = ("fifo", "least_loaded", "resource_aware", "priority")


def make_policy(name: str, cfg: SchedulerConfig) -> SchedulingPolicy:
    if name == "fifo":
        return FifoPolicy()
    if name == "least_loaded":
        return LeastLoadedPolicy()
    if name == "resource_aware":
        return ResourceAwarePolicy(cfg)
    if name == "priority":
        return PriorityPolicy(cfg)
    raise ValueError(f"unknown scheduling policy {name!r}; expected one of {POLICY_NAMES}")
