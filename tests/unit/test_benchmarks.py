import asyncio
import itertools
import json
import time
from pathlib import Path

import httpx
import pytest
import yaml

from apps.benchmark.__main__ import EXPERIMENTS, PROFILES
from benchmarks.harness.client import closed_loop, open_loop, outcome_of, send
from benchmarks.harness.recorder import Recorder, read_jsonl
from benchmarks.harness.server import merge
from benchmarks.harness.stats import across, describe, percentile, summarise
from benchmarks.workloads import RequestSpec, poisson_arrivals, requests


# ---------------------------------------------------------------- workloads
def test_workloads_are_reproducible_and_seed_dependent() -> None:
    def first(seed: int) -> list[RequestSpec]:
        return list(itertools.islice(requests(seed), 200))
    assert first(1) == first(1)
    assert first(1) != first(2)
    assert poisson_arrivals(5, 10, 30) == poisson_arrivals(5, 10, 30)
    assert 40 < sum(r.max_tokens for r in itertools.islice(requests(3), 5000)) / 5000 < 62  # documented mean: 51.2


def test_poisson_arrivals_have_the_requested_rate_and_stay_in_the_window() -> None:
    a = poisson_arrivals(1, 20, 500)
    assert a == sorted(a) and 0 < a[0] and a[-1] < 500
    assert 18.5 < len(a) / 500 < 21.5
    with pytest.raises(ValueError):
        poisson_arrivals(1, 0, 10)


# ---------------------------------------------------------------- statistics
def test_percentiles() -> None:
    xs = list(range(1, 101))
    assert percentile(xs, 0.5) == 50.5
    assert percentile(xs, 0.99) == pytest.approx(99.01)
    assert percentile([7], 0.99) == 7
    assert percentile([], 0.5) is None
    assert describe([None, 2.0, 4.0])["mean"] == 3.0
    assert describe([])["n"] == 0
    assert across([3.0, None, 1.0, 2.0]) == {"median": 2.0, "min": 1.0, "max": 3.0, "trials": 3}


def record(outcome: str, total: float, end: float, **kw: object) -> dict:
    return {"outcome": outcome, "total_s": total, "end_s": end, "ttft_s": None, "send_lag_s": 0.0, "code": None,
            "completion_tokens": 10} | kw


def test_summary_keeps_refusals_out_of_latency_and_late_completions_out_of_throughput() -> None:
    s = summarise([record("success", 1.0, 5.0), record("success", 3.0, 12.0),  # ended after the 10 s window
                   record("rejected", 0.001, 1.0, code="queue_full", completion_tokens=None)], 10.0)
    assert s["latency_s"]["min"] == 1.0 and s["latency_s"]["n"] == 2
    assert s["throughput_rps"] == 0.1 and s["output_tokens_per_s"] == 1.0
    assert s["success_rate"] == pytest.approx(2 / 3)
    assert s["outcomes"] == {"success": 2, "rejected": 1} and s["error_codes"] == {"queue_full": 1}
    assert summarise([], 10.0)["success_rate"] is None


@pytest.mark.parametrize("status,code,expected", [
    (200, None, "success"), (503, "queue_full", "rejected"), (503, "resource_exhausted", "rejected"),
    (504, "deadline_exceeded", "timeout"), (200, "deadline_exceeded", "timeout"), (400, "invalid_request", "client_error"),
    (200, "worker_failed", "error"), (None, "client_ReadError", "error"), (200, "truncated_stream", "error"),
])
def test_outcomes(status: int | None, code: str | None, expected: str) -> None:
    assert outcome_of(status, code) == expected


# ---------------------------------------------------------------- load generator
def sse(*events: dict, done: bool = True) -> bytes:
    return b"".join(f"data: {json.dumps(e)}\n\n".encode() for e in events) + (b"data: [DONE]\n\n" if done else b"")


def delta(text: str) -> dict:
    return {"choices": [{"delta": {"content": text}}]}


USAGE = {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}


def client(handler) -> httpx.AsyncClient:  # type: ignore[no-untyped-def]
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test")


async def test_send_records_a_stream() -> None:
    async with client(lambda _: httpx.Response(200, headers={"x-request-id": "r1"},
                                               content=sse(delta("a"), delta("b"), USAGE))) as http:
        r = await send(http, RequestSpec(0, "hi", 2), time.perf_counter())
    assert (r["outcome"], r["request_id"], r["chunks"], r["completion_tokens"]) == ("success", "r1", 2, 2)
    assert len(r["gaps_ms"]) == 1 and 0 <= r["ttft_s"] <= r["total_s"]


async def test_a_stream_that_just_stops_is_not_a_success() -> None:
    async with client(lambda _: httpx.Response(200, content=sse(delta("a"), done=False))) as http:
        r = await send(http, RequestSpec(0, "hi", 2), time.perf_counter())
    assert (r["outcome"], r["code"]) == ("error", "truncated_stream")


async def test_an_error_inside_a_stream_is_an_error() -> None:
    async with client(lambda _: httpx.Response(200, content=sse(delta("a"), {"error": {"code": "worker_failed"}}))) as http:
        r = await send(http, RequestSpec(0, "hi", 2), time.perf_counter())
    assert (r["outcome"], r["code"], r["chunks"]) == ("error", "worker_failed", 1)


async def test_latency_counts_from_the_schedule_when_late_and_from_sending_when_early() -> None:
    async with client(lambda _: httpx.Response(200, content=sse(delta("a"), USAGE))) as http:
        now = time.perf_counter()
        late = await send(http, RequestSpec(0, "hi", 2), now, due_s=-2.0)  # should have been sent 2 s ago
        early = await send(http, RequestSpec(0, "hi", 2), time.perf_counter(), due_s=5.0)
    assert late["total_s"] >= 2.0 and late["send_lag_s"] >= 2.0
    assert 0 <= early["ttft_s"] <= early["total_s"] < 1.0 and early["send_lag_s"] < 0


async def test_open_loop_does_not_wait_for_answers() -> None:
    running = peak = 0

    async def slow(_: httpx.Request) -> httpx.Response:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.3)
        running -= 1
        return httpx.Response(200, content=sse(delta("a"), USAGE))
    async with client(slow) as http:
        rs = await open_loop(http, requests(1), [0.0, 0.02, 0.04, 0.06], asyncio.Event())
    assert len(rs) == 4 and peak == 4


async def test_closed_loop_limits_concurrency_backs_off_and_stops_on_abort() -> None:
    running = peak = calls = 0
    abort = asyncio.Event()

    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal running, peak, calls
        calls += 1
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return httpx.Response(503, json={"error": {"code": "queue_full"}})
    async with client(handler) as http:
        rs = await closed_loop(http, requests(1), 3, 0.5, abort, backoff_s=0.2)
        assert peak == 3 and {r["outcome"] for r in rs} == {"rejected"}
        assert calls <= 3 * 4  # about one call per 0.2 s and client, not a spin
        abort.set()
        assert await closed_loop(http, requests(1), 3, 10, abort) == []


# ---------------------------------------------------------------- recording and configuration
def test_recorder_saves_raw_data_and_metadata_without_identifying_the_host(tmp_path: Path) -> None:
    rec = Recorder("demo", "smoke", {"x": 1}, 7, tmp_path)
    rec.write("requests", [{"total_s": 0.12345678}], trial=2)
    rec.event("kill", at_s=1.0)
    rec.close({"value": 0.1})
    assert read_jsonl(rec.dir / "requests.jsonl.gz") == [{"trial": 2, "total_s": 0.123457}] == rec.kept["requests"]
    assert read_jsonl(rec.dir / "events.jsonl.gz") == [{"kind": "kill", "at_s": 1.0}]
    text = (rec.dir / "metadata.json").read_text(encoding="utf-8")
    meta = json.loads(text)
    assert meta["completed"] and meta["seed"] == 7 and meta["params"] == {"x": 1} and meta["machine"]["packages"]
    for private in (Path.home().name, str(Path.home()), __import__("platform").node()):
        assert private not in text


def test_failed_runs_are_marked_incomplete(tmp_path: Path) -> None:
    rec = Recorder("demo", "smoke", {}, 7, tmp_path)
    rec.close(None, error="LowMemory: stopped")
    meta = json.loads((rec.dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["completed"] is False and not (rec.dir / "summary.json").exists()


def test_config_overrides_merge_deeply() -> None:
    assert merge({"a": {"b": 1, "c": 2}, "d": [1]}, {"a": {"c": 3}, "d": [2]}) == {"a": {"b": 1, "c": 3}, "d": [2]}


def test_profiles_define_every_experiment_with_the_same_parameters() -> None:
    full, smoke = (yaml.safe_load((PROFILES / f"{n}.yaml").read_text(encoding="utf-8")) for n in ("full", "smoke"))
    for p in (full, smoke):
        assert set(p["experiments"]) == set(EXPERIMENTS)
    for e in EXPERIMENTS:
        assert set(full["experiments"][e]) == set(smoke["experiments"][e]), e
    assert full["common"]["backend"] == "pytorch"  # published results must come from the real model
