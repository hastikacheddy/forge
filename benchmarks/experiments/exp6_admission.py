"""Experiment 6: rising load with and without admission control.

``overload``: Poisson arrivals at multiples of the measured capacity, with a deadline per
request. Three arms, so the effect of admission is not confused with that of the queue bound:

* ``unprotected``: no admission control and an effectively unlimited queue;
* ``queue_bound``: no admission control, the default queue of 16;
* ``admission``: admission control limits requests in flight, with the unlimited queue.

``memory``: another program takes memory in steps while clients keep sending. The admission
floor is set relative to the memory that is free at the start, so it is crossed while the machine
still has plenty; the ballast never takes free memory below ``ballast_keep_free_mb``.
"""

from __future__ import annotations

import asyncio
import contextlib
import subprocess
import sys
import time
from typing import Any, AsyncIterator

import psutil

from benchmarks.harness.client import closed_loop, open_loop
from benchmarks.harness.context import Context
from benchmarks.harness.http_client import LoadClient
from benchmarks.harness.server import Gateway, LoadRejected
from benchmarks.harness.stats import describe
from benchmarks.workloads import poisson_arrivals, requests

# Reads a number of megabytes per line and holds that much touched memory.
BALLAST = """
import sys
for line in sys.stdin:
    held = None
    held = bytearray(b"x") * (int(line) * 2**20)
    print("ok", flush=True)
"""


async def run(ctx: Context) -> dict[str, Any]:
    return {"overload": await overload(ctx), "memory": await memory(ctx)}


async def overload(ctx: Context) -> dict[str, Any]:
    p = ctx.p
    unlimited = {"max_queue_per_model": 100000, "max_queue_total": 100000}
    arms: dict[str, dict[str, Any]] = {
        "unprotected": {"scheduler": unlimited, "admission": {"enabled": False}},
        "queue_bound": {"admission": {"enabled": False}},
        "admission": {"scheduler": unlimited,
                      "admission": {"enabled": True, "max_in_flight": p["max_in_flight"],
                                    "min_available_memory_mb": 0, "max_memory_percent": 100}},
    }
    base = {"models": [ctx.model(replicas=2, threads=p["threads"])], "gateway": {"request_timeout_s": p["deadline_s"]}}
    async with ctx.gateway("overload/calibration", base | arms["queue_bound"]) as gw, ctx.clients(gw) as http:
        await ctx.warm_up(gw, http)
        cap = await ctx.capacity(gw, http, 4, p["calibration_s"])
    cells = []
    for trial in range(p["trials"]):
        k = trial % len(arms)
        for arm in (list(arms)[k:] + list(arms)[:k]):
            async with ctx.gateway(f"overload/{arm}", base | arms[arm]) as gw, ctx.clients(gw) as http:
                await ctx.warm_up(gw, http)
                for x in p["load_factors"]:
                    seed = ctx.seed + trial

                    async def load(h: LoadClient, abort: asyncio.Event) -> list[dict[str, Any]]:
                        return await open_loop(h, requests(seed), poisson_arrivals(seed, cap * x, p["duration_s"]),
                                               abort)
                    c = await ctx.phase(gw, http, p["duration_s"], load, repeatable=True, part="overload",
                                        arm=arm, load_factor=x, trial=trial)
                    rs = ctx.rec.kept["requests"][-c["requests"]:]
                    c["within_target"] = sum(r["outcome"] == "success" and r["total_s"] <= p["target_s"] for r in rs)
                    c["within_target_rps"] = c["within_target"] / p["duration_s"]
                    cells.append(c)
    return {"capacity_rps": cap, "deadline_s": p["deadline_s"], "target_s": p["target_s"],
            "max_in_flight": p["max_in_flight"], "cells": cells}


@contextlib.asynccontextmanager
async def _gateway_with_floor(ctx: Context, arm: str, enabled: bool) -> AsyncIterator[tuple[Gateway, float]]:
    """A gateway whose memory floor is a fixed distance below what is free now, and that floor.

    Free memory on a desktop drifts by hundreds of MB within a minute, so the floor is measured for
    each arm. If it drifts past the floor before the model is loaded, FORGE rightly refuses the
    load; that is not what is being tested, so measure again."""
    attempts = 4
    for attempt in range(1, attempts + 1):
        floor = psutil.virtual_memory().available / 2**20 - ctx.p["floor_below_free_mb"]
        gw = ctx.gateway(f"memory/{arm}", {
            "models": [ctx.model(replicas=2, threads=ctx.p["threads"])],
            # worker_memory_estimate_mb: request admission is under test, not the check before a load.
            "admission": {"enabled": enabled, "min_available_memory_mb": floor, "max_memory_percent": 100,
                          "worker_memory_estimate_mb": 1}})
        try:
            await gw.__aenter__()
        except LoadRejected as e:
            ctx.rec.note(f"memory part, {arm} admission control, start {attempt} of {attempts} refused: {e}")
            if attempt == attempts:
                raise
            await asyncio.sleep(3)
            continue
        try:
            yield gw, floor
        finally:
            await gw.__aexit__(None, None, None)
        return


async def memory(ctx: Context) -> dict[str, Any]:
    p = ctx.p
    peak = p["ballast_peak_mb"]
    free = psutil.virtual_memory().available / 2**20
    out: dict[str, Any] = {"skipped": False, "ballast_peak_mb": peak, "arms": {}}
    if free - peak < p["ballast_keep_free_mb"]:
        ctx.rec.note(f"memory part skipped: {free:.0f} MB free is not enough for a {peak} MB ballast")
        return {"skipped": True, "available_mb": free}
    steps = [0, peak // 2, peak, 0]
    step_s = p["memory_step_s"]
    for arm, enabled in (("without", False), ("with", True)):
        async with _gateway_with_floor(ctx, arm, enabled) as (gw, floor), ctx.clients(gw) as http:
            await ctx.warm_up(gw, http)
            ballast = subprocess.Popen([sys.executable, "-c", BALLAST], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       text=True)
            stdin, stdout = ballast.stdin, ballast.stdout
            assert stdin is not None and stdout is not None

            async def load(h: LoadClient, abort: asyncio.Event) -> list[dict[str, Any]]:
                t0 = time.perf_counter()

                async def squeeze() -> None:
                    for i, mb in enumerate(steps):
                        await asyncio.sleep(max(0.0, t0 + i * step_s - time.perf_counter()))
                        stdin.write(f"{mb}\n")
                        stdin.flush()
                        await asyncio.to_thread(stdout.readline)
                        ctx.rec.event("ballast", arm=arm, t=time.perf_counter() - t0, held_mb=mb)
                records, _ = await asyncio.gather(
                    closed_loop(h, requests(ctx.seed), 4, len(steps) * step_s, abort, t0=t0), squeeze())
                return records
            try:
                c = await ctx.phase(gw, http, len(steps) * step_s, load, part="memory", arm=arm)
            finally:
                ballast.kill()
                ballast.wait()
        rs = ctx.rec.kept["requests"][-c["requests"]:]
        samples = [s for s in ctx.rec.kept["samples"] if s.get("part") == "memory" and s["arm"] == arm]
        c["floor_mb"] = floor
        c["steps"] = []
        for i, mb in enumerate(steps):
            a, b = i * step_s, (i + 1) * step_s
            part = [r for r in rs if a <= r["start_s"] < b]
            c["steps"].append({
                "ballast_mb": mb, "requests": len(part), "success": sum(r["outcome"] == "success" for r in part),
                "rejected": sum(r["outcome"] == "rejected" for r in part),
                "available_mb": describe(s["available_mb"] for s in samples if a <= s["t"] < b)})
        out["arms"][arm] = c
    return out
