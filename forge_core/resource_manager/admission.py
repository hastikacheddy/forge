"""Admission control: decide predictably whether new work may enter.

Checks, in order (the first failing check decides):

1. in-flight requests (running + queued, all models) < ``max_in_flight``  -> 503 overloaded
2. available system memory >= ``min_available_memory_mb``               -> 503 resource_exhausted
3. system memory percent <= ``max_memory_percent``                     -> 503 resource_exhausted
4. system CPU averaged over the window <= ``max_cpu_percent``           -> 503 resource_exhausted

Model loads are admitted only if available memory minus the estimated
footprint of the new workers stays above ``min_available_memory_mb``.
The estimate is the largest worker RSS observed so far, or
``worker_memory_estimate_mb`` before any worker has reported.

With ``enabled: false`` only the scheduler's queue bounds apply (this is
the "without admission control" arm of Experiment 6).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from forge_core.config import AdmissionConfig
from forge_core.errors import Conflict, Overloaded
from forge_core.resource_manager.monitor import ResourceSnapshot


@dataclass
class AdmissionStats:
    admitted: int = 0
    rejected: dict[str, int] = field(default_factory=dict)

    def reject(self, reason: str) -> None:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1


class AdmissionController:
    def __init__(self, cfg: AdmissionConfig) -> None:
        self.cfg = cfg
        self.stats = AdmissionStats()

    def check_request(self, snap: ResourceSnapshot, in_flight: int) -> None:
        if not self.cfg.enabled:
            self.stats.admitted += 1
            return
        c = self.cfg
        if in_flight >= c.max_in_flight:
            self.stats.reject("max_in_flight")
            raise Overloaded(f"{in_flight} requests in flight (limit {c.max_in_flight})", code="overloaded",
                             retry_after_s=1.0)
        if snap.memory_available_mb < c.min_available_memory_mb:
            self.stats.reject("memory_available")
            raise Overloaded(f"available memory {snap.memory_available_mb:.0f} MB is below the "
                             f"{c.min_available_memory_mb:.0f} MB floor", code="resource_exhausted",
                             retry_after_s=5.0)
        if snap.memory_percent > c.max_memory_percent:
            self.stats.reject("memory_percent")
            raise Overloaded(f"system memory at {snap.memory_percent:.0f}% (limit {c.max_memory_percent:.0f}%)",
                             code="resource_exhausted", retry_after_s=5.0)
        if snap.cpu_percent_avg > c.max_cpu_percent:
            self.stats.reject("cpu")
            raise Overloaded(f"system CPU at {snap.cpu_percent_avg:.0f}% (limit {c.max_cpu_percent:.0f}%)",
                             code="resource_exhausted", retry_after_s=2.0)
        self.stats.admitted += 1

    def worker_estimate_mb(self, observed_rss_mb: list[float]) -> float:
        return max(observed_rss_mb) if observed_rss_mb else self.cfg.worker_memory_estimate_mb

    def check_load(self, snap: ResourceSnapshot, n_workers: int, observed_rss_mb: list[float]) -> float:
        """Raise if starting ``n_workers`` would breach the memory floor; return the estimate used."""
        est = self.worker_estimate_mb(observed_rss_mb)
        if not self.cfg.enabled:
            return est
        after = snap.memory_available_mb - est * n_workers
        if after < self.cfg.min_available_memory_mb:
            self.stats.reject("load_memory")
            raise Conflict(f"starting {n_workers} worker(s) (~{est:.0f} MB each) would leave {after:.0f} MB "
                           f"available, below the {self.cfg.min_available_memory_mb:.0f} MB floor",
                           code="insufficient_memory")
        return est
