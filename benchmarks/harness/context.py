"""What an experiment needs to run: parameters, recording, gateways and measured load phases."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable

import httpx
import psutil

from benchmarks.harness.client import closed_loop, send
from benchmarks.harness.http_client import LoadClient
from benchmarks.harness.interference import CpuMeter
from benchmarks.harness.recorder import Recorder
from benchmarks.harness.server import MODEL, Gateway, wait_for
from benchmarks.harness.stats import describe, generator_limited, summarise
from benchmarks.workloads import requests

Load = Callable[[LoadClient, asyncio.Event], Awaitable[list[dict[str, Any]]]]


class WrongWorkload(RuntimeError):
    """Requests did not do the work the experiment describes, so its results would be misleading."""


class Suspended(RuntimeError):
    """The computer slept, or stood still for seconds, during a measurement."""


class LowMemory(RuntimeError):
    """Free memory fell below the safety floor; the experiment was stopped."""


@dataclass
class Context:
    p: dict[str, Any]  # parameters of this experiment
    common: dict[str, Any]
    seed: int
    rec: Recorder
    scratch: Path
    _n: int = field(default=0, init=False)

    # ------------------------------------------------------------------ configuration
    def model(self, id: str = MODEL, *, backend: str | None = None, replicas: int = 1, slots: int = 1,
              threads: int = 1, options: dict[str, Any] | None = None) -> dict[str, Any]:
        """A model entry. With the smoke profile's fake backend, timing numbers mean nothing."""
        kind = backend or self.common["backend"]
        opts = options if options is not None else (
            {"ignore_stop_tokens": True} if kind == "pytorch" else self.common["fake_options"])
        return {"id": id, "version": "1.0.0", "backend": kind, "replicas": replicas, "max_concurrency": slots,
                "torch_threads": threads, "backend_options": opts}

    def gateway(self, label: str, overrides: dict[str, Any], **kw: Any) -> Gateway:
        self._n += 1
        gw = Gateway(self.scratch / f"gw{self._n}", overrides, **kw)
        self.rec.meta["gateway_configs"][label] = gw.config
        return gw

    def check_memory(self) -> None:
        free = psutil.virtual_memory().available / 2**20
        if free < self.common["memory_floor_mb"]:
            raise LowMemory(f"{free:.0f} MB free is below the floor of {self.common['memory_floor_mb']} MB")

    @contextlib.asynccontextmanager
    async def clients(self, gw: Gateway) -> AsyncIterator[LoadClient]:
        async with LoadClient(gw.url, gw.headers) as http:
            yield http

    async def warm_up(self, gw: Gateway, http: LoadClient, model: str = MODEL) -> None:
        """Run every worker a few times; these requests are not recorded."""
        slots = sum(w["max_concurrency"] for w in await gw.workers())
        specs = requests(self.seed - 1)
        for _ in range(self.common["warmup_rounds"]):
            await asyncio.gather(*(send(http, next(specs), time.perf_counter(), model=model) for _ in range(slots)))
        await gw.idle()

    # ------------------------------------------------------------------ measurement
    async def phase(self, gw: Gateway, http: LoadClient, duration_s: float, load: Load,
                    repeatable: bool = False, **labels: Any) -> dict[str, Any]:
        """Run one load phase, record everything raw and return its summary.

        A ``repeatable`` phase is repeated if other programs used too much CPU. The discarded attempt
        stays in the raw data, marked ``discarded``, and is listed in the metadata."""
        limit, attempts = self.common["max_other_cpu_percent"], self.common["max_attempts"]
        for attempt in itertools.count(1):
            await self.wait_until_quiet()
            out, records, samples = await self._measure(gw, http, duration_s, load, labels)
            disturbed = out["other_cpu_percent"] > limit
            again = disturbed and repeatable and attempt < attempts
            extra = {"discarded": True, "attempt": attempt} if again else {}
            self.rec.write("requests", records, **labels, **extra)
            self.rec.write("samples", samples, **labels, **extra)
            if not again:
                break
            print(f"    {_label(labels)}: repeating, other programs used {out['other_cpu_percent']:.0f}% CPU", flush=True)
            self.rec.meta.setdefault("repeated", []).append(
                {**labels, "attempt": attempt, "other_cpu_percent": round(out["other_cpu_percent"], 1),
                 "p50_ms": None if out["latency_s"]["p50"] is None else round(out["latency_s"]["p50"] * 1e3, 1)})
        out["disturbed"] = disturbed
        if disturbed:
            self._warn(f"{_label(labels)}: other programs used {out['other_cpu_percent']:.0f}% CPU")
        if out["generator_limited"]:
            self._warn(f"{_label(labels)}: the load generator added {_ms(out['outside_server_s']['p95'])} at p95; "
                       "do not trust these latencies")
        print(f"    {_label(labels)}: {out['throughput_rps']:.1f} req/s, p50 {_ms(out['latency_s']['p50'])}, "
              f"p99 {_ms(out['latency_s']['p99'])}, {out['outcomes']}", flush=True)
        return out

    async def wait_until_quiet(self) -> None:
        """Wait until other programs use at most ``quiet_cpu_percent``, or ``max_wait_s`` is over."""
        quiet, t0, told = self.common["quiet_cpu_percent"], time.perf_counter(), False
        while quiet < 100:
            meter = CpuMeter.start()
            await asyncio.sleep(2.0)
            other, waited = meter.other_percent(), time.perf_counter() - t0
            if other <= quiet:
                break
            if waited > self.common["max_wait_s"]:
                self._warn(f"started although other programs used {other:.0f}% CPU, after waiting {waited:.0f} s")
                break
            if not told:
                print(f"    waiting: other programs use {other:.0f}% CPU", flush=True)
                told = True
            await asyncio.sleep(5.0)

    def _warn(self, text: str) -> None:
        self.rec.note(text)
        print(f"    WARNING: {text}", flush=True)

    async def _measure(self, gw: Gateway, http: LoadClient, duration_s: float, load: Load, labels: dict[str, Any],
                       ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        self.check_memory()
        await gw.idle()
        abort = asyncio.Event()
        samples: list[dict[str, Any]] = []
        busy0 = await gw.busy_slot_seconds()
        cpu = CpuMeter.start()
        t0 = time.perf_counter()
        sampler = asyncio.create_task(self._sample(gw, t0, samples, abort))
        try:
            records = await load(http, abort)
        finally:
            sampler.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sampler
        elapsed = time.perf_counter() - t0
        other = cpu.other_percent()
        await gw.idle()
        busy1 = await gw.busy_slot_seconds()
        slots = {w["worker_id"]: w["max_concurrency"] for w in await gw.workers()}
        server = gw.finished_requests()
        for r in records:
            r["server"] = server.get(r["request_id"])
        times = [0.0, *(s["t"] for s in samples), elapsed]
        if max(b - a for a, b in zip(times, times[1:])) > self.common["max_standstill_s"]:
            raise Suspended(f"the computer slept or stood still during {_label(labels)}")
        if abort.is_set():
            raise LowMemory(f"stopped during {labels}: free memory fell below {self.common['memory_floor_mb']} MB")
        self.check_output_lengths(gw, records)
        # Until the last request ended, so open- and closed-loop phases are comparable.
        util = {w: (busy1.get(w, 0.0) - busy0.get(w, 0.0)) / (elapsed * n) for w, n in slots.items()}
        out = {**labels, "duration_s": duration_s, "elapsed_s": elapsed, **summarise(records, duration_s),
               "other_cpu_percent": other, "worker_utilisation": util,
               "utilisation": sum(util.values()) / len(util) if util else None,
               **{k: describe(s[k] for s in samples) for k in
                  ("waiting", "workers_rss_mb", "gateway_rss_mb", "available_mb", "cpu_percent", "client_cpu_percent")}}
        out["generator_limited"] = generator_limited(out)
        return out, records, samples

    @staticmethod
    def check_output_lengths(gw: Gateway, records: list[dict[str, Any]]) -> None:
        if not any(m.get("backend_options", {}).get("ignore_stop_tokens") for m in gw.config["models"]):
            return
        wrong = [r for r in records if r["outcome"] == "success" and r["completion_tokens"] != r["max_tokens"]]
        if wrong:
            raise WrongWorkload(f"{len(wrong)} of {len(records)} requests did not produce max_tokens tokens, e.g. "
                                f"{wrong[0]['completion_tokens']} instead of {wrong[0]['max_tokens']}")

    async def _sample(self, gw: Gateway, t0: float, out: list[dict[str, Any]], abort: asyncio.Event) -> None:
        me = psutil.Process()
        me.cpu_percent(None)
        psutil.cpu_percent(None)
        while True:
            await asyncio.sleep(self.common["sample_interval_s"])
            free = psutil.virtual_memory().available / 2**20
            if free < self.common["memory_floor_mb"]:
                abort.set()
            try:
                queues = (await gw.admin.get("/admin/queue")).json()["models"]
                res = (await gw.admin.get("/admin/resources")).json()
            except httpx.HTTPError:
                continue
            out.append({
                "t": time.perf_counter() - t0, "waiting": sum(q["waiting"] for q in queues),
                "active": sum(q["active"] for q in queues), "workers_rss_mb": res["totals"]["workers_rss_mb"],
                "gateway_rss_mb": res["system"]["gateway_rss_mb"], "available_mb": free,
                "cpu_percent": psutil.cpu_percent(None), "client_cpu_percent": me.cpu_percent(None),
                "worker_cpu_percent": {w["worker_id"]: w["cpu_percent"] for w in res["workers"]},
            })

    async def capacity(self, gw: Gateway, http: LoadClient, clients: int, duration_s: float) -> float:
        """Requests per second with every slot kept busy; open-loop rates are set relative to it."""
        async def load(h: LoadClient, abort: asyncio.Event) -> list[dict[str, Any]]:
            return await closed_loop(h, requests(self.seed + 999), clients, duration_s, abort)
        return (await self.phase(gw, http, duration_s, load, repeatable=True, phase="calibration"))["throughput_rps"]


def _ms(s: float | None) -> str:
    return "n/a" if s is None else f"{s * 1000:.0f} ms"


def _label(labels: dict[str, Any]) -> str:
    return " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in labels.items())


__all__ = ["Context", "LowMemory", "wait_for"]
