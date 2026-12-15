"""Resource monitoring.

Sampled periodically on the event loop (cheap psutil calls); GPU telemetry
comes from ``nvidia-smi`` in a thread, at a slower interval, and is simply
absent when no NVIDIA GPU/driver is present. Worker-level numbers (RSS, CPU)
come from worker heartbeats and are joined in by the control plane.

System CPU and memory are machine-wide, so other applications on the host
(e.g. a browser) count against the thresholds. That is deliberate:
admission control protects the machine, not just FORGE.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import psutil

from forge_core.config import ResourcesConfig

log = logging.getLogger("forge.resources")


@dataclass(frozen=True)
class GpuSample:
    index: int
    name: str
    utilization_percent: float
    memory_used_mb: float
    memory_total_mb: float


@dataclass(frozen=True)
class ResourceSnapshot:
    ts: float
    cpu_percent: float  # system-wide, latest sample
    cpu_percent_avg: float  # system-wide, averaged over cpu_window_s
    logical_cpus: int
    memory_total_mb: float
    memory_available_mb: float
    memory_percent: float
    gateway_rss_mb: float
    gpus: tuple[GpuSample, ...] = field(default_factory=tuple)
    gpu_available: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["gpus"] = [asdict(g) for g in self.gpus]
        return d


def query_nvidia_smi(timeout_s: float = 3.0) -> list[GpuSample] | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout_s, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            continue
        try:
            gpus.append(GpuSample(int(parts[0]), parts[1], float(parts[2]), float(parts[3]), float(parts[4])))
        except ValueError:
            continue
    return gpus


class ResourceMonitor:
    def __init__(self, cfg: ResourcesConfig) -> None:
        self.cfg = cfg
        self._proc = psutil.Process()
        n = max(1, int(round(cfg.cpu_window_s / cfg.sample_interval_s)))
        self._cpu: deque[float] = deque(maxlen=n)
        self._gpus: tuple[GpuSample, ...] = ()
        self._gpu_available = False
        self._gpu_last = 0.0
        self._task: asyncio.Task | None = None
        psutil.cpu_percent(None)  # prime
        self._latest = self._sample()

    def _sample(self) -> ResourceSnapshot:
        cpu = psutil.cpu_percent(None)
        self._cpu.append(cpu)
        vm = psutil.virtual_memory()
        return ResourceSnapshot(
            ts=time.time(), cpu_percent=cpu, cpu_percent_avg=round(sum(self._cpu) / len(self._cpu), 1),
            logical_cpus=psutil.cpu_count() or 1, memory_total_mb=round(vm.total / 2**20, 1),
            memory_available_mb=round(vm.available / 2**20, 1), memory_percent=vm.percent,
            gateway_rss_mb=round(self._proc.memory_info().rss / 2**20, 1),
            gpus=self._gpus, gpu_available=self._gpu_available,
        )

    async def _refresh_gpu(self) -> None:
        if self.cfg.gpu == "off" or time.monotonic() - self._gpu_last < self.cfg.gpu_interval_s:
            return
        self._gpu_last = time.monotonic()
        gpus = await asyncio.get_running_loop().run_in_executor(None, query_nvidia_smi)
        self._gpu_available = gpus is not None and len(gpus) > 0
        self._gpus = tuple(gpus or ())

    async def _run(self) -> None:
        while True:
            try:
                await self._refresh_gpu()
                self._latest = self._sample()
            except Exception:
                log.exception("resource sampling failed")
            await asyncio.sleep(self.cfg.sample_interval_s)

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run(), name="resource-monitor")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def snapshot(self) -> ResourceSnapshot:
        return self._latest
