"""Experiment 4: inject faults and measure detection, recovery and what clients lose.

Worker kills hit the real model under load. Hangs, crashes at an exact token and load
errors cannot be provoked reliably in a real model, so those use the fake backend in
real worker processes: detection and recovery times are real, generation is not.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from datetime import datetime
from typing import Any

import psutil

from benchmarks.harness.client import closed_loop, send
from benchmarks.harness.context import Context
from benchmarks.harness.http_client import LoadClient
from benchmarks.harness.server import MODEL, Gateway, wait_for
from benchmarks.harness.stats import describe, summarise
from benchmarks.workloads import RequestSpec, requests

FAKE = "fake"
RESTART = {"max_restarts": 3, "window_s": 8, "backoff_initial_s": 0.5, "backoff_max_s": 30}


async def run(ctx: Context) -> dict[str, Any]:
    out = {}
    for name, fn in (("worker_kill", worker_kill), ("worker_hang", worker_hang), ("crash_retry", crash_retry),
                     ("invalid_checkpoint", invalid_checkpoint), ("load_failure", load_failure),
                     ("queue_saturation", queue_saturation), ("malformed_requests", malformed_requests),
                     ("client_cancellation", client_cancellation)):
        print(f"  {name}", flush=True)
        ctx.check_memory()
        out[name] = await fn(ctx)
    return out


def fake_config(ctx: Context, options: dict[str, Any], replicas: int = 2, **extra: Any) -> dict[str, Any]:
    return {"models": [ctx.model(FAKE, backend="fake", replicas=replicas, options={"ctx": 4096} | options)],
            "admission": {"enabled": False}, "workers": {"restart": RESTART}, **extra}


# ------------------------------------------------------------------ worker termination
async def worker_kill(ctx: Context) -> dict[str, Any]:
    p = ctx.p
    cfg = {"models": [ctx.model(replicas=2, threads=p["threads"])], "admission": {"enabled": False},
           "workers": {"restart": RESTART}}
    kills: list[dict[str, Any]] = []
    async with ctx.gateway("worker_kill", cfg) as gw, ctx.clients(gw) as http:
        await ctx.warm_up(gw, http)
        duration = p["kills"] * p["kill_period_s"]

        async def load(h: LoadClient, abort: asyncio.Event) -> list[dict[str, Any]]:
            t0 = time.perf_counter()

            async def killer() -> None:
                for i in range(p["kills"]):
                    await asyncio.sleep(max(0.0, t0 + 1 + i * p["kill_period_s"] - time.perf_counter()))
                    ws = await gw.workers()
                    w = next((x for x in ws if x["state"] == "BUSY"), ws[0])
                    at_s, at = time.perf_counter() - t0, time.time()
                    psutil.Process(w["pid"]).kill()
                    res = await _watch_recovery(gw, w, at)
                    kills.append(ctx.rec.event("worker_kill", n=i, worker_id=w["worker_id"], at_s=at_s, **res))
            records, _ = await asyncio.gather(
                closed_loop(h, requests(ctx.seed), p["kill_clients"], duration, abort, t0=t0), killer())
            return records
        s = await ctx.phase(gw, http, duration, load, fault="worker_kill")
        stats = (await gw.queue())["reliability"]
    return {"kills": len(kills), "detection_s": describe(k["detection_s"] for k in kills),
            "recovery_s": describe(k["recovery_s"] for k in kills), "requests": s["requests"],
            "lost": s["requests"] - s["success"], "error_codes": s["error_codes"], "retried": s["retried"],
            "reliability": stats}


async def _watch_recovery(gw: Gateway, w: dict[str, Any], at: float) -> dict[str, float]:
    """Seconds from wall time ``at`` until the supervisor saw the failure and until the worker was READY
    again, taken from the supervisor's own state history."""
    old = {(t["at"], t["to"]) for t in w["recent_transitions"]}
    seen: set[tuple[float, str]] = set()
    end = time.perf_counter() + 60
    while time.perf_counter() < end:
        cur = next(x for x in await gw.workers() if x["worker_id"] == w["worker_id"])
        seen |= {(t["at"], t["to"]) for t in cur["recent_transitions"]} - old
        down = sorted(t for t, s in seen if s not in ("READY", "BUSY"))
        up = sorted(t for t, s in seen if s == "READY" and down and t > down[0])
        if cur["incarnation"] > w["incarnation"] and up:
            return {"detection_s": down[0] - at, "recovery_s": up[0] - at}
        await asyncio.sleep(0.02)
    raise TimeoutError(f"worker {w['worker_id']} did not recover")


# ------------------------------------------------------------------ hangs and crashes at a known token
async def worker_hang(ctx: Context) -> dict[str, Any]:
    """A worker that stops producing tokens but keeps sending heartbeats."""
    p = ctx.p
    rel = {"stall_timeout_s": p["stall_timeout_s"], "cancel_grace_s": p["cancel_grace_s"]}
    return {**rel, **await _token_faults(ctx, "hang", p["hangs"], reliability=rel)}


async def crash_retry(ctx: Context) -> dict[str, Any]:
    """A worker that dies on a request."""
    return await _token_faults(ctx, "crash", ctx.p["crashes"])


async def _token_faults(ctx: Context, kind: str, n: int, **extra: Any) -> dict[str, Any]:
    """Trigger ``kind`` before the first token and after two tokens. Each trigger fires once, so a
    retry of the same request can succeed."""
    out: dict[str, Any] = {}
    for name, after in (("before_first_token", 0), ("mid_stream", 2)):
        once = ctx.scratch / f"{kind}_{name}"
        once.mkdir(parents=True)
        # The delay lets each token leave the worker process before the fault; without it a "mid-stream" crash
        # can destroy its own tokens unsent, which the control plane rightly treats as nothing produced.
        cfg = fake_config(ctx, {"n_tokens": 10, "delay": 0.02, "crash_after_tokens": after,
                                "fault_once_dir": str(once)}, **extra)
        rows = []
        async with ctx.gateway(f"{kind}/{name}", cfg) as gw, ctx.clients(gw) as http:
            for i in range(n):
                before = {w["worker_id"]: w["incarnation"] for w in await gw.workers()}
                at = time.perf_counter()
                r = await send(http, RequestSpec(i, f"__{kind}__", 10), at, model=FAKE)

                async def replaced() -> bool:
                    ws = await gw.workers()
                    return (any(w["incarnation"] > before[w["worker_id"]] for w in ws)
                            and all(w["state"] == "READY" for w in ws))
                if await wait_for(replaced, 60, 0.02) is None:
                    raise TimeoutError(f"worker was not replaced after {kind}")
                server = gw.finished_requests().get(r["request_id"]) or {}
                rows.append(ctx.rec.event(f"worker_{kind}", variant=name, n=i, outcome=r["outcome"], code=r["code"],
                                          client_total_s=r["total_s"], tokens_received=r["chunks"],
                                          attempts=server.get("attempts"), recovery_s=time.perf_counter() - at))
                (once / f"{kind}.once").unlink(missing_ok=True)
                await asyncio.sleep(RESTART["window_s"] / 2)  # stay below the restart limit
        out[name] = {"n": len(rows), "outcomes": dict(Counter(r["outcome"] for r in rows)),
                     "codes": dict(Counter(r["code"] for r in rows if r["code"])),
                     "client_total_s": describe(r["client_total_s"] for r in rows),
                     "recovery_s": describe(r["recovery_s"] for r in rows),
                     "attempts": describe(r["attempts"] for r in rows),
                     "tokens_received": describe(r["tokens_received"] for r in rows)}
    return out


# ------------------------------------------------------------------ models that cannot load
async def invalid_checkpoint(ctx: Context) -> dict[str, Any]:
    """Weights damaged on disk after registration. Nothing is mocked: one byte of the file is flipped."""
    cfg = {"models": [ctx.model(threads=ctx.p["threads"]), ctx.model("damaged") | {"replicas": 0}],
           "admission": {"enabled": False}}
    rows = []
    async with ctx.gateway("invalid_checkpoint", cfg) as gw, ctx.clients(gw) as http:
        f = gw.home / "checkpoints" / "damaged" / "1.0.0" / "model.pt"
        data = bytearray(f.read_bytes())
        data[len(data) // 2] ^= 0xFF
        f.write_bytes(data)
        for i in range(ctx.p["bad_loads"]):
            t = time.perf_counter()
            r = await gw.admin.post("/admin/models/damaged/load", json={"wait": True})
            took = time.perf_counter() - t
            rows.append(ctx.rec.event("invalid_checkpoint", n=i, http_status=r.status_code, took_s=took,
                                      code=r.json().get("error", {}).get("code")))
        ok = await send(http, RequestSpec(0, "Hello!", 16), time.perf_counter())
        started = [w for w in await gw.workers() if w["model_id"] == "damaged"]
    return {"n": len(rows), "codes": dict(Counter(str(r["code"]) for r in rows)),
            "statuses": dict(Counter(r["http_status"] for r in rows)),
            "detection_s": describe(r["took_s"] for r in rows),
            "worker_processes_started": len(started), "other_model_still_serves": ok["outcome"] == "success"}


async def load_failure(ctx: Context) -> dict[str, Any]:
    """The artifact is valid but the backend cannot load it: a first load, and a version switch."""
    cfg = fake_config(ctx, {"n_tokens": 10, "fail_load_version": "1.0.1"}, replicas=1)
    cfg["models"].append(ctx.model("broken", backend="fake", options={"fail_load": True}) | {"replicas": 0})
    loads: list[dict[str, Any]] = []
    swaps: list[dict[str, Any]] = []
    async with ctx.gateway("load_failure", cfg, extra_versions={FAKE: ["1.0.1"]}) as gw, ctx.clients(gw) as http:
        for i in range(ctx.p["bad_loads"]):
            for kind, rows, path, body in (("load", loads, "broken/load", {"wait": True}),
                                           ("replace", swaps, f"{FAKE}/replace", {"version": "1.0.1"})):
                t = time.perf_counter()
                r = await gw.admin.post(f"/admin/models/{path}", json=body)
                took = time.perf_counter() - t
                after = await send(http, RequestSpec(i, "hi", 10), time.perf_counter(), model=FAKE)
                rows.append(ctx.rec.event("load_failure", operation=kind, n=i, http_status=r.status_code, took_s=took,
                                          code=r.json().get("error", {}).get("code"), next_request=after["outcome"]))
    return {k: {"n": len(v), "codes": dict(Counter(str(r["code"]) for r in v)),
                "reported_after_s": describe(r["took_s"] for r in v),
                "other_requests_ok": all(r["next_request"] == "success" for r in v)}
            for k, v in (("load", loads), ("replace", swaps))}


# ------------------------------------------------------------------ bad or excessive requests
async def queue_saturation(ctx: Context) -> dict[str, Any]:
    """A burst far above capacity: 2 slots + 16 queue places."""
    p = ctx.p
    cfg = {"models": [ctx.model(replicas=2, threads=p["threads"])], "admission": {"enabled": False}}
    rows: list[dict[str, Any]] = []
    drained = []
    async with ctx.gateway("queue_saturation", cfg) as gw, ctx.clients(gw) as http:
        await ctx.warm_up(gw, http)
        for b in range(p["bursts"]):
            specs = requests(ctx.seed + b)
            t0 = time.perf_counter()
            part = list(await asyncio.gather(*(send(http, next(specs), t0) for _ in range(p["burst_size"]))))
            await gw.idle()
            drained.append(time.perf_counter() - t0)
            after = await send(http, next(specs), time.perf_counter())
            ctx.rec.write("requests", part, fault="queue_saturation", burst=b)
            ctx.rec.event("burst", n=b, drained_after_s=drained[-1], next_request=after["outcome"])
            rows += part
    s = summarise(rows, sum(drained))
    return {"bursts": p["bursts"], "burst_size": p["burst_size"], "outcomes": s["outcomes"],
            "error_codes": s["error_codes"], "rejection_latency_s": s["rejection_latency_s"],
            "accepted_latency_s": s["latency_s"], "drained_after_s": describe(drained)}


def _chat(**kw: Any) -> dict[str, Any]:
    return {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], **kw}


MALFORMED: dict[str, Any] = {
    "not_json": "{not json",
    "missing_messages": {"model": MODEL},
    "empty_messages": _chat(messages=[]),
    "wrong_type": _chat(messages="hello"),
    "unknown_role": _chat(messages=[{"role": "robot", "content": "hi"}]),
    "negative_max_tokens": _chat(max_tokens=-1),
    "too_long_for_context": _chat(max_tokens=100000),
    "unknown_model": _chat(model="no-such-model"),
    "path_as_model": _chat(model="../../secret"),
}


async def malformed_requests(ctx: Context) -> dict[str, Any]:
    out = {}
    cfg = {"models": [ctx.model(threads=ctx.p["threads"])], "admission": {"enabled": False}}
    async with ctx.gateway("malformed_requests", cfg) as gw, ctx.clients(gw) as http:
        done0 = (await gw.workers())[0]["completed_requests"]
        for name, body in MALFORMED.items():
            rows = []
            for i in range(ctx.p["malformed_repeats"]):
                kw = ({"content": body, "headers": {"Content-Type": "application/json"}} if isinstance(body, str)
                      else {"json": body})
                t = time.perf_counter()
                r = await gw.admin.post("/v1/chat/completions", **kw)
                rows.append(ctx.rec.event("malformed", case=name, n=i, http_status=r.status_code,
                                          took_s=time.perf_counter() - t, code=r.json()["error"]["code"]))
            out[name] = {"statuses": dict(Counter(r["http_status"] for r in rows)),
                         "codes": dict(Counter(r["code"] for r in rows)),
                         "took_s": describe(r["took_s"] for r in rows)}
        ok = await send(http, RequestSpec(0, "Hello!", 16), time.perf_counter())
        reached = (await gw.workers())[0]["completed_requests"] - done0 - 1
    return {"cases": out, "completed_by_a_worker": reached, "next_request": ok["outcome"]}


# ------------------------------------------------------------------ clients that leave
async def client_cancellation(ctx: Context) -> dict[str, Any]:
    """Clients that hang up while running and while queued (fake backend, 20 ms per token)."""
    cfg = fake_config(ctx, {"n_tokens": 200, "delay": 0.02}, replicas=1)
    running: list[dict[str, Any]] = []
    queued: list[dict[str, Any]] = []
    async with ctx.gateway("client_cancellation", cfg) as gw, ctx.clients(gw) as http:

        async def active() -> bool:
            return (await gw.queue(FAKE))["active"] >= 1

        async def one_waiting() -> bool:
            return (await gw.queue(FAKE))["waiting"] == 1

        async def none_waiting() -> bool:
            return (await gw.queue(FAKE))["waiting"] == 0

        for i in range(ctx.p["cancellations"]):
            # 200 tokens would take at least 4 s if the disconnect were not noticed.
            r = await send(http, RequestSpec(i, "x", 200), time.perf_counter(), model=FAKE, disconnect_after=5)
            running.append(r)
            await gw.idle()
            t0 = time.perf_counter()
            blocker = asyncio.create_task(send(http, RequestSpec(i, "x", 40), t0, model=FAKE))
            await wait_for(active, 5, 0.002)
            waiting = asyncio.create_task(send(http, RequestSpec(i, "x", 40), t0, model=FAKE))
            if await wait_for(one_waiting, 5, 0.002) is None:
                raise TimeoutError("second request was not queued")
            waiting.cancel()
            left = await wait_for(none_waiting, 5, 0.002)
            other = await blocker
            queued.append(ctx.rec.event("cancel_while_queued", n=i, left_queue_after_s=left,
                                        # true only if it left while the other request still held the slot
                                        before_other_finished=left is not None and left < 0.02 * 40,
                                        other_request=other["outcome"]))
            await gw.idle()
        released = {x["request_id"]: datetime.fromisoformat(x["ts"]).timestamp() for x in gw.log_lines()
                    if x.get("stage") == "released"}
        ev = [ctx.rec.event("cancel_while_running", n=i,
                            slot_released_after_s=released[r["request_id"]] - r["closed_wall"])
              for i, r in enumerate(running)]
    return {"running": {"n": len(ev), "slot_released_after_s": describe(e["slot_released_after_s"] for e in ev)},
            "queued": {"n": len(queued), "left_queue_after_s": describe(q["left_queue_after_s"] for q in queued),
                       "before_other_finished": all(q["before_other_finished"] for q in queued),
                       "other_request_unaffected": all(q["other_request"] == "success" for q in queued)}}
