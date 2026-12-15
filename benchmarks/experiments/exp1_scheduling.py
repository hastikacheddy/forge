"""Experiment 1: do fifo, least_loaded and resource_aware behave differently?

These policies choose the same request (the oldest) and differ only in which
*free worker* gets it. So there is something to compare only when more than one
worker has a free slot. Three scenarios:

* ``one_slot``: one generation per worker, moderate load. Any free worker is idle.
* ``two_slots``: two generations per worker, moderate load. A policy can now put a
  second request on a busy worker while another worker is idle.
* ``saturated``: one slot per worker, more clients than slots. There is rarely a choice.

Every (scenario, trial) replays the same seeded requests and arrival times for each
policy, on a fresh gateway, with the policy order rotated between trials.
"""

from __future__ import annotations

import asyncio
from typing import Any

from benchmarks.harness.client import closed_loop, open_loop
from benchmarks.harness.context import Context
from benchmarks.harness.http_client import LoadClient
from benchmarks.workloads import poisson_arrivals, requests

POLICIES = ("fifo", "least_loaded", "resource_aware")


async def run(ctx: Context) -> dict[str, Any]:
    p = ctx.p
    cells: list[dict[str, Any]] = []
    rates: dict[str, float] = {}

    def config(policy: str, slots: int) -> dict[str, Any]:
        return {"models": [ctx.model(replicas=p["workers"], slots=slots, threads=p["threads"])],
                "scheduler": {"policy": policy, "max_queue_per_model": 64}, "admission": {"enabled": False}}

    for scenario in p["scenarios"]:
        slots = 2 if scenario == "two_slots" else 1
        if scenario != "saturated":
            async with ctx.gateway(f"{scenario}/calibration", config("least_loaded", slots)) as gw, ctx.clients(gw) as http:
                await ctx.warm_up(gw, http)
                cap = await ctx.capacity(gw, http, p["workers"] * slots * 2, p["calibration_s"])
                rates[scenario] = cap * p["load"]
        for trial in range(p["trials"]):
            k = trial % len(POLICIES)
            for policy in POLICIES[k:] + POLICIES[:k]:
                seed = ctx.seed + trial
                async with ctx.gateway(f"{scenario}/{policy}", config(policy, slots)) as gw, ctx.clients(gw) as http:
                    await ctx.warm_up(gw, http)

                    async def load(h: LoadClient, abort: asyncio.Event) -> list[dict[str, Any]]:
                        if scenario == "saturated":
                            return await closed_loop(h, requests(seed), p["saturated_clients"], p["duration_s"], abort)
                        return await open_loop(h, requests(seed),
                                               poisson_arrivals(seed, rates[scenario], p["duration_s"]), abort)

                    cells.append(await ctx.phase(gw, http, p["duration_s"], load, repeatable=True,
                                                 scenario=scenario, policy=policy, trial=trial))
    return {"offered_rps": rates, "cells": cells}
