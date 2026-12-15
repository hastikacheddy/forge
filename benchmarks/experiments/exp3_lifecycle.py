"""Experiment 3: cost of loading, unloading and replacing a model.

Memory is read two ways: worker process RSS (exact, but shared pages count) and the
change in the machine's available memory (what the host really gets back, but other
programs move it too).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import psutil

from benchmarks.harness.client import closed_loop
from benchmarks.harness.context import Context
from benchmarks.harness.http_client import LoadClient
from benchmarks.harness.server import MODEL, wait_for
from benchmarks.harness.stats import describe, summarise
from benchmarks.workloads import requests


def available_mb() -> float:
    return psutil.virtual_memory().available / 2**20


async def settled_available_mb(seconds: float) -> float:
    """Mean of readings over ``seconds``; a single reading is too noisy."""
    xs = []
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        xs.append(available_mb())
        await asyncio.sleep(0.1)
    return sum(xs) / len(xs)


async def run(ctx: Context) -> dict[str, Any]:
    return {**await load_unload(ctx), "replacement": await replacement(ctx)}


async def load_unload(ctx: Context) -> dict[str, Any]:
    p = ctx.p
    rows = []
    async with ctx.gateway("load_unload", {"models": [ctx.model(threads=p["threads"])],
                                           "admission": {"enabled": False}}) as gw:
        await gw.admin.post(f"/admin/models/{MODEL}/unload", json={"wait": True})
        for i in range(p["cycles"]):
            ctx.check_memory()
            before = await settled_available_mb(p["settle_s"])
            t = time.perf_counter()
            r = await gw.admin.post(f"/admin/models/{MODEL}/load", json={"wait": True})
            load_s = time.perf_counter() - t
            r.raise_for_status()
            loaded = await settled_available_mb(p["settle_s"])
            w = (await gw.workers())[0]
            pid = w["pid"]
            t = time.perf_counter()
            (await gw.admin.post(f"/admin/models/{MODEL}/unload", json={"wait": True})).raise_for_status()
            unload_s = time.perf_counter() - t
            after = await settled_available_mb(p["settle_s"])
            rows.append(ctx.rec.event(
                "load_cycle", cycle=i, load_s=load_s, worker_load_s=w["load_s"], process_start_s=load_s - w["load_s"],
                unload_s=unload_s, worker_rss_mb=w["rss_mb"], available_before_mb=before,
                available_loaded_mb=loaded, available_after_mb=after, used_by_load_mb=before - loaded,
                released_mb=after - loaded, process_gone=not psutil.pid_exists(pid)))
            print(f"    cycle {i}: load {load_s:.2f} s, unload {unload_s:.2f} s, RSS {w['rss_mb']} MB", flush=True)
    keys = ("load_s", "worker_load_s", "process_start_s", "unload_s", "worker_rss_mb", "used_by_load_mb", "released_mb")
    return {"cycles": len(rows), "load_unload": {k: describe(r[k] for r in rows) for k in keys},
            "all_worker_processes_gone": all(r["process_gone"] for r in rows)}


async def replacement(ctx: Context) -> dict[str, Any]:
    """Switch between two versions (same weights) while clients keep sending requests."""
    p = ctx.p
    cfg = {"models": [ctx.model(replicas=2, threads=p["threads"])], "admission": {"enabled": False}}
    swaps: list[dict[str, Any]] = []
    async with (ctx.gateway("replacement", cfg, extra_versions={MODEL: ["1.0.1"]}) as gw, ctx.clients(gw) as http):
        await ctx.warm_up(gw, http)
        duration = p["swaps"] * p["swap_period_s"] + p["swap_lead_s"]

        async def load(h: LoadClient, abort: asyncio.Event) -> list[dict[str, Any]]:
            t0 = time.perf_counter()

            async def swapper() -> None:
                for i in range(p["swaps"]):
                    await asyncio.sleep(max(0.0, t0 + p["swap_lead_s"] + i * p["swap_period_s"] - time.perf_counter()))
                    target = "1.0.1" if i % 2 == 0 else "1.0.0"
                    start = time.perf_counter() - t0
                    r = await gw.admin.post(f"/admin/models/{MODEL}/replace", json={"version": target})
                    switched = time.perf_counter() - t0
                    peak = len(await gw.workers())

                    async def old_gone() -> bool:
                        return all(w["version"] == target for w in await gw.workers())
                    drained = await wait_for(old_gone, 30)
                    swaps.append(ctx.rec.event("replacement", swap=i, to_version=target, http_status=r.status_code,
                                               start_s=start, switched_s=switched, switch_took_s=switched - start,
                                               old_workers_gone_after_s=drained, workers_at_switch=peak))
            records, _ = await asyncio.gather(
                closed_loop(h, requests(ctx.seed), p["swap_clients"], duration, abort, t0=t0), swapper())
            return records

        total = await ctx.phase(gw, http, duration, load, phase="replacement")
    rows = [r for r in _records(ctx) if r.get("phase") == "replacement"]
    windows = [(s["start_s"], s["switched_s"] + (s["old_workers_gone_after_s"] or 0.0)) for s in swaps]

    def during(r: dict[str, Any]) -> bool:
        return any(r["start_s"] < b and r["end_s"] > a for a, b in windows)
    inside, outside = [r for r in rows if during(r)], [r for r in rows if not during(r)]
    return {"swaps": len(swaps), "switch_took_s": describe(s["switch_took_s"] for s in swaps),
            "old_workers_gone_after_s": describe(s["old_workers_gone_after_s"] for s in swaps),
            "all_succeeded": all(s["http_status"] == 200 for s in swaps),
            "during": summarise(inside, duration), "outside": summarise(outside, duration),
            "workers_rss_mb": total["workers_rss_mb"], "total": total}


def _records(ctx: Context) -> list[dict[str, Any]]:
    return ctx.rec.kept["requests"]
