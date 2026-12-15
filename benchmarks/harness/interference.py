"""Was anything else using the machine while we measured?

Compares the CPU time of the whole host with that of the benchmark and all its child processes
(gateway, workers). The rest belongs to other programs. The limit is set in the profile, before a
run, and looks only at CPU time, never at the result being measured.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass

import psutil


def host_busy_s() -> float:
    t = psutil.cpu_times()
    # On Linux, guest time is already part of user time.
    idle = t.idle + getattr(t, "iowait", 0.0) + getattr(t, "guest", 0.0) + getattr(t, "guest_nice", 0.0)
    return sum(t) - idle


@dataclass
class CpuMeter:
    """Start it before a measurement; processes started later are not counted as ours."""

    started: float
    busy_s: float
    ours: dict[psutil.Process, float]

    @classmethod
    def start(cls) -> CpuMeter:
        me = psutil.Process()
        ours = {}
        for p in [me, *me.children(recursive=True)]:
            with contextlib.suppress(psutil.Error):
                t = p.cpu_times()
                ours[p] = t.user + t.system
        return cls(time.perf_counter(), host_busy_s(), ours)

    def other_percent(self) -> float:
        """Share of all CPU time since the start that other programs used."""
        own = 0.0
        for p, before in self.ours.items():
            with contextlib.suppress(psutil.Error):  # ended: its last CPU time is lost and counts as "other"
                t = p.cpu_times()
                own += t.user + t.system - before
        total = (time.perf_counter() - self.started) * (psutil.cpu_count() or 1)
        return max(0.0, 100 * (host_busy_s() - self.busy_s - own) / total)
