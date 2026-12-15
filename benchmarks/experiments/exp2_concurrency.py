"""Experiment 2: throughput, tail latency and refusals as concurrency grows.

Closed loop (each client waits for its answer before sending again) with the
default bounded queue of 16. Deployments differ in workers x torch threads, which
tests the Milestone 1 prediction that several small workers use this CPU better
than one worker with many threads. Admission control is off so that only the queue
bound refuses work; Experiment 6 covers admission.
"""

from __future__ import annotations

import asyncio
from typing import Any

from benchmarks.harness.client import closed_loop
from benchmarks.harness.context import Context
from benchmarks.harness.http_client import LoadClient
from benchmarks.workloads import requests


async def run(ctx: Context) -> dict[str, Any]:
    p = ctx.p
    cells: list[dict[str, Any]] = []
    for trial in range(p["trials"]):
        # Reverse the order on odd trials, so slow drift (heat, other programs) does not favour one deployment.
        for workers, threads in p["deployments"][:: -1 if trial % 2 else 1]:
            name = f"{workers}x{threads}"
            cfg = {"models": [ctx.model(replicas=workers, threads=threads)], "admission": {"enabled": False}}
            async with ctx.gateway(name, cfg) as gw, ctx.clients(gw) as http:
                await ctx.warm_up(gw, http)
                for n in p["clients"]:
                    async def load(h: LoadClient, abort: asyncio.Event) -> list[dict[str, Any]]:
                        return await closed_loop(h, requests(ctx.seed + trial), n, p["duration_s"], abort)
                    cells.append(await ctx.phase(gw, http, p["duration_s"], load, repeatable=True,
                                                 deployment=name, workers=workers, threads=threads, clients=n, trial=trial))
    return {"queue_limit": 16, "cells": cells}
