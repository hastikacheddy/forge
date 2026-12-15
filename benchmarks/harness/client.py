"""Asynchronous load generator.

Why not Locust: it measures whole HTTP responses, while these experiments need
the arrival time of every streamed token and the id that links each request to
the server's record of it. An asyncio client of this size does that without
another dependency. Connections come from ``benchmarks.harness.http_client``.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncIterator, Iterable, Iterator

from benchmarks.harness.http_client import HttpError, LoadClient, Response
from benchmarks.workloads import RequestSpec

REFUSED = frozenset({"queue_full", "overloaded", "resource_exhausted", "circuit_open", "model_unavailable",
                     "model_not_loaded"})


def outcome_of(status: int | None, code: str | None) -> str:
    if code is None and status == 200:
        return "success"
    if code in REFUSED:
        return "rejected"
    if code == "deadline_exceeded":
        return "timeout"
    if status is not None and 400 <= status < 500:
        return "client_error"
    return "error"


async def send(http: LoadClient, spec: RequestSpec, t0: float, *, model: str = "forge-tiny",
               due_s: float | None = None, stream: bool = True, disconnect_after: int | None = None) -> dict[str, Any]:
    """Send one request and record it. Times are seconds since ``t0`` unless named ``*_s`` durations.

    ``due_s`` is when an open-loop schedule wanted the request sent. Latencies count from there, so a
    generator that falls behind cannot hide queueing ("coordinated omission"). ``disconnect_after``
    closes the connection once that many tokens have arrived.
    """
    body: dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": spec.prompt}],
                            "max_tokens": spec.max_tokens, "temperature": 0, "stream": stream}
    if stream:
        body["stream_options"] = {"include_usage": True}
    sent = time.perf_counter()
    due = t0 + due_s if due_s is not None else sent
    start = min(due, sent)  # Windows timers may wake the generator up to 16 ms early
    status: int | None = None
    code: str | None = None
    rid: str | None = None
    usage: dict[str, Any] = {}
    stamps: list[float] = []
    closed_wall: float | None = None
    try:
        async with await http.post("/v1/chat/completions", json.dumps(body).encode(), spec.headers) as r:
            status, rid = r.status, r.headers.get("x-request-id")
            if status != 200 or not stream:
                data = json.loads(await r.body())
                code = data["error"]["code"] if "error" in data else None
                usage = data.get("usage") or {}
            else:
                async for ev in _events(r):
                    if "error" in ev:
                        code = ev["error"]["code"]
                    elif ev.get("usage"):
                        usage = ev["usage"]
                    elif ev["choices"] and ev["choices"][0]["delta"].get("content"):
                        stamps.append(time.perf_counter())
                        if disconnect_after is not None and len(stamps) >= disconnect_after:
                            closed_wall = time.time()
                            break
    except HttpError:
        code = "connection_failed"
    end = time.perf_counter()
    if closed_wall is None and stream and code is None and status == 200 and not usage:
        code = "truncated_stream"  # the connection ended without a result or an error event
    return {
        "i": spec.index, "max_tokens": spec.max_tokens, "start_s": start - t0, "end_s": end - t0,
        "send_lag_s": sent - due, "http_status": status, "code": code, "request_id": rid,
        "outcome": "disconnected" if closed_wall is not None else outcome_of(status, code),
        "total_s": end - start, "wire_s": end - sent, "ttft_s": stamps[0] - start if stamps else None,
        "gaps_ms": [round((b - a) * 1000, 3) for a, b in zip(stamps, stamps[1:])],
        "chunks": len(stamps), "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"), "closed_wall": closed_wall,
    }


async def _events(r: Response) -> AsyncIterator[dict[str, Any]]:
    buf = b""
    async for part in r.chunks():
        *events, buf = (buf + part).split(b"\n\n")
        for e in events:
            if e.startswith(b"data: ") and e != b"data: [DONE]":
                yield json.loads(e[6:])


async def closed_loop(http: LoadClient, specs: Iterator[RequestSpec], clients: int, duration_s: float,
                      abort: asyncio.Event, *, backoff_s: float = 0.25, t0: float | None = None,
                      **kw: Any) -> list[dict[str, Any]]:
    """``clients`` clients, each sending its next request when the previous one ends.

    After a refusal a client waits ``backoff_s``; without that, refused clients would spin.
    """
    t0 = t0 if t0 is not None else time.perf_counter()
    out: list[dict[str, Any]] = []

    async def one() -> None:
        while time.perf_counter() - t0 < duration_s and not abort.is_set():
            r = await send(http, next(specs), t0, **kw)
            out.append(r)
            if r["outcome"] != "success":
                await asyncio.sleep(backoff_s)

    await asyncio.gather(*(one() for _ in range(clients)))
    return out


async def open_loop(http: LoadClient, specs: Iterator[RequestSpec], arrivals: Iterable[float],
                    abort: asyncio.Event, **kw: Any) -> list[dict[str, Any]]:
    """Send at the scheduled times whether or not earlier requests have finished."""
    t0 = time.perf_counter()
    tasks = []
    for due in arrivals:
        delay = t0 + due - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        if abort.is_set():
            break
        tasks.append(asyncio.create_task(send(http, next(specs), t0, due_s=due, **kw)))
    return list(await asyncio.gather(*tasks))
