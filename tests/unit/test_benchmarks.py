import asyncio
import gzip
import itertools
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil
import pytest
import yaml

from apps.benchmark.__main__ import EXPERIMENTS, PROFILES
from benchmarks import report
from benchmarks.harness.client import closed_loop, open_loop, outcome_of, send
from benchmarks.harness.context import Context
from benchmarks.harness.http_client import LoadClient
from benchmarks.harness.interference import CpuMeter
from benchmarks.harness.recorder import Recorder, read_jsonl
from benchmarks.harness.server import merge
from benchmarks.harness.stats import across, describe, generator_limited, percentile, summarise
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
    return {"outcome": outcome, "total_s": total, "end_s": end, "ttft_s": None, "send_lag_s": 0.0, "wire_s": total, "code": None,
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
    (200, "worker_failed", "error"), (None, "connection_failed", "error"), (200, "truncated_stream", "error"),
])
def test_outcomes(status: int | None, code: str | None, expected: str) -> None:
    assert outcome_of(status, code) == expected


# ---------------------------------------------------------------- load generator
def event(e: dict) -> bytes:
    data = f"data: {json.dumps(e)}\n\n".encode()
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"


def delta(text: str) -> bytes:
    return event({"choices": [{"delta": {"content": text}}]})


OK = b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\nx-request-id: r1\r\n\r\n"
END = event({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}) + b"0\r\n\r\n"
SPEC = RequestSpec(0, "hi", 2)


def refusal(code: str) -> bytes:
    body = json.dumps({"error": {"code": code}}).encode()
    return f"HTTP/1.1 503 X\r\ncontent-length: {len(body)}\r\n\r\n".encode() + body


class Server:
    """Answers every request with fixed bytes (after ``delay``) and counts what happens."""

    def __init__(self, reply: bytes, delay: float = 0.0, hang_up: bool = False) -> None:
        self.reply, self.delay, self.hang_up = reply, delay, hang_up
        self.connections = self.requests = self.running = self.peak = self.closed_by_client = 0

    async def _serve(self, r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        self.connections += 1
        try:
            while True:
                head = (await r.readuntil(b"\r\n\r\n")).decode().lower()
                await r.readexactly(int(head.split("content-length: ")[1].split("\r\n")[0]))
                self.requests += 1
                self.running += 1
                self.peak = max(self.peak, self.running)
                await asyncio.sleep(self.delay)
                w.write(self.reply)
                await w.drain()
                self.running -= 1
                if self.hang_up:
                    break
        except (asyncio.IncompleteReadError, ConnectionError):
            self.closed_by_client += 1
        finally:
            w.close()

    async def __aenter__(self) -> LoadClient:
        self.server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        self.client = LoadClient(f"http://127.0.0.1:{port}", {"Authorization": "Bearer x"})
        return self.client

    async def __aexit__(self, *exc: object) -> None:
        await self.client.__aexit__(*exc)
        self.server.close()


async def test_send_records_a_stream_and_reuses_the_connection() -> None:
    s = Server(OK + delta("a") + delta("b") + END)
    async with s as http:
        for _ in range(3):
            r = await send(http, SPEC, time.perf_counter())
            assert (r["outcome"], r["request_id"], r["chunks"], r["completion_tokens"]) == ("success", "r1", 2, 2)
            assert len(r["gaps_ms"]) == 1 and 0 <= r["ttft_s"] <= r["total_s"]
    assert (s.connections, s.requests) == (1, 3)


async def test_events_split_across_network_chunks_are_reassembled() -> None:
    data = b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
    parts = b"".join(b"%x\r\n%s\r\n" % (len(p), p) for p in (data[:10], data[10:30], data[30:]))
    async with Server(OK + parts + END) as http:
        r = await send(http, SPEC, time.perf_counter())
    assert (r["outcome"], r["chunks"]) == ("success", 1)


@pytest.mark.parametrize("reply,hang_up,expected", [
    (OK + delta("a") + b"0\r\n\r\n", False, ("error", "truncated_stream")),  # ended without a result
    (OK + delta("a"), True, ("error", "connection_failed")),  # connection died mid-stream
    (OK + delta("a") + event({"error": {"code": "worker_failed"}}) + b"0\r\n\r\n", False, ("error", "worker_failed")),
    (refusal("queue_full"), False, ("rejected", "queue_full")),
    (b"", True, ("error", "connection_failed")),
])
async def test_failed_requests_are_never_successes(reply: bytes, hang_up: bool, expected: tuple[str, str]) -> None:
    async with Server(reply, hang_up=hang_up) as http:
        r = await send(http, SPEC, time.perf_counter())
    assert (r["outcome"], r["code"]) == expected


async def test_disconnect_closes_the_connection() -> None:
    s = Server(OK + delta("a") * 5)  # never finishes
    async with s as http:
        r = await send(http, SPEC, time.perf_counter(), disconnect_after=3)
        assert (r["outcome"], r["chunks"]) == ("disconnected", 3) and r["closed_wall"]
        async with asyncio.timeout(2):
            while not s.closed_by_client:
                await asyncio.sleep(0.01)


async def test_latency_counts_from_the_schedule_when_late_and_from_sending_when_early() -> None:
    async with Server(OK + delta("a") + END) as http:
        late = await send(http, SPEC, time.perf_counter(), due_s=-2.0)  # should have been sent 2 s ago
        early = await send(http, SPEC, time.perf_counter(), due_s=5.0)
    assert late["total_s"] >= 2.0 and late["send_lag_s"] >= 2.0 and late["wire_s"] < 1.0
    assert 0 <= early["ttft_s"] <= early["total_s"] < 1.0 and early["send_lag_s"] < 0


async def test_open_loop_does_not_wait_for_answers() -> None:
    s = Server(OK + delta("a") + END, delay=0.3)
    async with s as http:
        rs = await open_loop(http, requests(1), [0.0, 0.02, 0.04, 0.06], asyncio.Event())
    assert len(rs) == 4 and s.peak == 4


async def test_closed_loop_limits_concurrency_backs_off_and_stops_on_abort() -> None:
    abort = asyncio.Event()
    s = Server(refusal("queue_full"), delay=0.01)
    async with s as http:
        rs = await closed_loop(http, requests(1), 3, 0.5, abort, backoff_s=0.2)
        assert s.peak == 3 and {r["outcome"] for r in rs} == {"rejected"}
        assert s.requests <= 3 * 4  # about one request per 0.2 s and client, not a spin
        abort.set()
        assert await closed_loop(http, requests(1), 3, 10, abort) == []


async def test_generator_adds_little_delay_at_64_clients() -> None:
    # The httpx-based version added seconds here, which went unnoticed until the results looked wrong.
    async with Server(OK + delta("a") * 50 + END, delay=0.2) as http:
        rs = await closed_loop(http, requests(1), 64, 1.5, asyncio.Event())
    assert len(rs) >= 64 * 4
    assert percentile([r["total_s"] for r in rs], 0.95) < 0.5


def test_generator_limited_flags_only_delay_outside_the_server() -> None:
    def summary(outside: float, latency: float) -> dict:
        return {"outside_server_s": {"p95": outside}, "latency_s": {"p95": latency}}
    assert not generator_limited(summary(0.005, 0.02))  # 5 ms is noise
    assert not generator_limited(summary(0.1, 2.0))
    assert generator_limited(summary(3.7, 4.0))


# ---------------------------------------------------------------- interference
def test_cpu_used_by_other_programs_is_measured_and_our_own_is_not() -> None:
    meter = CpuMeter.start()
    end = time.perf_counter() + 1.0
    while time.perf_counter() < end:  # our own work
        pass
    ours_only = meter.other_percent()
    meter = CpuMeter.start()
    code = "import time; t = time.perf_counter()\nwhile time.perf_counter() - t < 60: pass"
    others = [subprocess.Popen([sys.executable, "-c", code]) for _ in range(2)]  # started later, so not "ours"
    try:
        time.sleep(2.0)
        with_others = meter.other_percent()
    finally:
        for p in others:
            for q in [*psutil.Process(p.pid).children(recursive=True), p]:
                q.kill()
    # Two busy cores; half of that is enough for a test on a machine that does other things too.
    assert with_others > ours_only + 100 / (psutil.cpu_count() or 1)


def _context(tmp_path: Path, others: list[float]) -> Context:
    """A context whose measurements find the given CPU use by other programs, one after the other."""
    common = {"max_other_cpu_percent": 8, "max_attempts": 3, "quiet_cpu_percent": 100, "max_wait_s": 0}
    ctx = Context({}, common, 1, Recorder("demo", "smoke", {}, 1, tmp_path), tmp_path)
    found = iter(others)

    async def measure(*_: object) -> tuple[dict, list[dict], list[dict]]:
        x = next(found)
        return ({"other_cpu_percent": x, "latency_s": {"p50": 1.0, "p99": 1.0}, "throughput_rps": 1.0, "outcomes": {},
                 "generator_limited": False}, [{"x": x}], [])
    ctx._measure = measure  # type: ignore[method-assign]
    return ctx


@pytest.mark.parametrize("others,repeatable,used,discarded,disturbed", [
    ([3, 50], True, 3, [], False),  # quiet at once
    ([50, 9, 8], True, 8, [50, 9], False),  # repeated until quiet
    ([50, 40, 30], True, 30, [50, 40], True),  # gave up, and says so
    ([50, 3], False, 50, [], True),  # has side effects, cannot be repeated
])
async def test_disturbed_trials_are_repeated_openly(tmp_path: Path, others: list[float], repeatable: bool, used: float,
                                                   discarded: list[float], disturbed: bool) -> None:
    ctx = _context(tmp_path, others)
    out = await ctx.phase(None, None, 1.0, None, repeatable=repeatable, trial=0)  # type: ignore[arg-type]
    assert (out["other_cpu_percent"], out["disturbed"]) == (used, disturbed)
    assert [r["x"] for r in ctx.rec.kept["requests"] if r.get("discarded")] == discarded
    assert [r["other_cpu_percent"] for r in ctx.rec.meta.get("repeated", [])] == discarded
    assert bool(ctx.rec.meta["notes"]) == disturbed


# ---------------------------------------------------------------- recording and configuration
def test_recorder_saves_raw_data_and_metadata_without_identifying_the_host(tmp_path: Path) -> None:
    rec = Recorder("demo", "smoke", {"x": 1}, 7, tmp_path)
    # Really happened: a fault-injection option contained a temporary directory.
    rec.meta["gateway_configs"]["a"] = {"dirs": [str(Path(tempfile.gettempdir()) / "x"), str(Path.home() / "y")]}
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


# ---------------------------------------------------------------- report
@pytest.mark.parametrize("x,text", [(None, "n/a"), (0, "0"), (0.0, "0"), (1234, "1,234"), (1234.5, "1,230"), (9.9996, "10.0"),
                                    (0.04567, "0.0457"), (2.0, "2"), (38.9, "38.9"), (float("nan"), "n/a")])
def test_report_numbers(x: float | None, text: str) -> None:
    assert report.num(x) == text


def test_published_results_match_the_raw_data(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    new = report.build(out=tmp_path)
    assert new.read_text(encoding="utf-8") == (report.OUT / "results.md").read_text(encoding="utf-8")
    assert {p.name for p in tmp_path.glob("*.png")} == {p.name for p in report.OUT.glob("*.png")}


def test_published_results_do_not_identify_the_host() -> None:
    private = [s.lower() for s in (Path.home().name, __import__("platform").node()) if len(s) > 3]
    for f in report.RESULTS.rglob("*"):
        if f.is_file():
            text = (gzip.decompress(f.read_bytes()) if f.suffix == ".gz" else f.read_bytes()).decode("utf-8").lower()
            assert not any(s in text for s in private), f


def test_incomplete_and_smoke_runs_are_not_published(tmp_path: Path) -> None:
    for i, (profile, completed) in enumerate((("full", True), ("full", False), ("smoke", True))):
        d = tmp_path / f"{i}-exp1_scheduling"
        d.mkdir()
        (d / "metadata.json").write_text(json.dumps({"experiment": "exp1_scheduling", "profile": profile,
                                                     "completed": completed}), encoding="utf-8")
        (d / "summary.json").write_text("{}", encoding="utf-8")
    assert report.latest_runs(tmp_path) == {"exp1_scheduling": tmp_path / "0-exp1_scheduling"}


def test_config_overrides_merge_deeply() -> None:
    assert merge({"a": {"b": 1, "c": 2}, "d": [1]}, {"a": {"c": 3}, "d": [2]}) == {"a": {"b": 1, "c": 3}, "d": [2]}


def test_profiles_define_every_experiment_with_the_same_parameters() -> None:
    full, smoke = (yaml.safe_load((PROFILES / f"{n}.yaml").read_text(encoding="utf-8")) for n in ("full", "smoke"))
    for p in (full, smoke):
        assert set(p["experiments"]) == set(EXPERIMENTS)
    for e in EXPERIMENTS:
        assert set(full["experiments"][e]) == set(smoke["experiments"][e]), e
    assert full["common"]["backend"] == "pytorch"  # published results must come from the real model
