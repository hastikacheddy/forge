"""Experiment 5: what a streaming client sees, and what happens when it leaves.

* ``grid``: time to first token, gap between tokens and total time, by concurrency and prompt length.
* ``delivery``: streamed against non-streamed, one request at a time.
* ``connection``: the same request over a shared client, a new connection, and a new client each
  time. Explains the client-side delay seen in Milestones 2 and 4.
* ``disconnect``: clients that close the connection mid-stream, with the real model.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import Any

import httpx

from benchmarks.harness.client import closed_loop, new_client, send
from benchmarks.harness.context import Context
from benchmarks.harness.server import Gateway
from benchmarks.harness.stats import describe
from benchmarks.workloads import LONG_PROMPT, SHORT_PROMPTS, RequestSpec, requests


async def run(ctx: Context) -> dict[str, Any]:
    p = ctx.p
    cfg = {"models": [ctx.model(replicas=2, threads=p["threads"])], "admission": {"enabled": False}}
    async with ctx.gateway("streaming", cfg) as gw, ctx.clients(gw) as http:
        await ctx.warm_up(gw, http)
        grid = []
        for trial in range(p["trials"]):
            for length, prompts in (("short", SHORT_PROMPTS), ("long", (LONG_PROMPT,))):
                for n in p["clients"]:
                    async def load(h, abort):  # type: ignore[no-untyped-def]
                        return await closed_loop(h, requests(ctx.seed + trial, ((p["tokens"], 1.0),), prompts), n,
                                                 p["duration_s"], abort)
                    g = await ctx.phase(gw, http, p["duration_s"], load, part="grid", prompt=length, clients=n,
                                        trial=trial)
                    rs = [r for r in ctx.rec.kept["requests"][-g["requests"]:] if r["outcome"] == "success"]
                    g["gap_ms"] = describe(x for r in rs for x in r["gaps_ms"])
                    g["prompt_tokens"] = describe(r["prompt_tokens"] for r in rs)
                    grid.append(g)
        return {"grid": grid, "delivery": await delivery(ctx, http), "connection": await connection(ctx, gw),
                "disconnect": await disconnect(ctx, gw, http)}


async def delivery(ctx: Context, http: httpx.AsyncClient) -> dict[str, Any]:
    out: dict[str, list[dict[str, Any]]] = {"streamed": [], "not_streamed": []}
    for i in range(ctx.p["repeats"]):
        for name, stream in (("streamed", True), ("not_streamed", False)):
            spec = RequestSpec(i, SHORT_PROMPTS[0], ctx.p["tokens"])
            out[name].append(await send(http, spec, time.perf_counter(), stream=stream))
    for name, rows in out.items():
        ctx.rec.write("requests", rows, part="delivery", delivery=name)
    # Without streaming, nothing arrives before the whole answer does.
    return {name: {"total_s": describe(r["total_s"] for r in rows),
                   "first_output_s": describe(r["ttft_s"] if name == "streamed" else r["total_s"] for r in rows)}
            for name, rows in out.items()}


async def connection(ctx: Context, gw: Gateway) -> dict[str, Any]:
    spec = RequestSpec(0, SHORT_PROMPTS[0], 16)
    last = RequestSpec(0, spec.prompt, 16, {"Connection": "close"})  # the server closes after answering
    out: dict[str, list[dict[str, Any]]] = {"shared_client": [], "new_connection": [], "new_client": []}
    async with new_client(gw.url, gw.headers) as shared:
        for _ in range(ctx.p["repeats"]):
            await send(shared, spec, time.perf_counter())  # makes sure a connection is open
            out["shared_client"].append(await send(shared, last, time.perf_counter()))
            out["new_connection"].append(await send(shared, spec, time.perf_counter()))
            t0 = time.perf_counter()
            async with new_client(gw.url, gw.headers) as own:
                out["new_client"].append(await send(own, spec, t0, due_s=0.0))  # construction time counts
    server = gw.finished_requests()
    for name, rows in out.items():
        for r in rows:
            r["server"] = server[r["request_id"]]
        ctx.rec.write("requests", rows, part="connection", connection=name)
    return {name: {"client_total_s": describe(r["total_s"] for r in rows),
                   "server_total_s": describe(r["server"]["duration_s"] for r in rows),
                   "outside_server_s": describe(r["total_s"] - r["server"]["duration_s"] for r in rows)}
            for name, rows in out.items()}


async def disconnect(ctx: Context, gw: Gateway, http: httpx.AsyncClient) -> dict[str, Any]:
    rows = []
    for i in range(ctx.p["disconnects"]):
        rows.append(await send(http, RequestSpec(i, SHORT_PROMPTS[3], 200), time.perf_counter(), disconnect_after=5))
        await gw.idle()
    await asyncio.sleep(0.5)  # let the worker write its log
    released = {x["request_id"]: datetime.fromisoformat(x["ts"]).timestamp() for x in gw.log_lines()
                if x.get("stage") == "released"}
    generated = {x["request_id"]: x for x in gw.worker_log_lines() if x.get("stage") == "generated"}
    ev = []
    for r in rows:
        g = generated.get(r["request_id"], {})
        ev.append(ctx.rec.event(
            "disconnect", outcome=r["outcome"], tokens_requested=200, tokens_received=r["chunks"],
            tokens_generated=g.get("completion_tokens"), worker_finish_reason=g.get("finish_reason"),
            slot_released_after_s=released[r["request_id"]] - r["closed_wall"] if r["closed_wall"] else None))
    return {"n": len(ev), "slot_released_after_s": describe(e["slot_released_after_s"] for e in ev),
            "tokens_generated": describe(e["tokens_generated"] for e in ev),
            "cancelled_in_worker": sum(e["worker_finish_reason"] == "cancelled" for e in ev)}
