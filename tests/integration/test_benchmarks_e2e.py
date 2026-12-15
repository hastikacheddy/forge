"""Every experiment runs end to end against a real gateway and real worker processes (fake backend)."""

import itertools
import json
import time
from pathlib import Path
from typing import Any

import pytest

from apps.benchmark.__main__ import EXPERIMENTS, run_experiment
from benchmarks.harness.client import send
from benchmarks.harness.context import Context, WrongWorkload
from benchmarks.harness.http_client import LoadClient
from benchmarks.harness.recorder import read_jsonl
from benchmarks.harness.server import Gateway, LoadRejected
from benchmarks.workloads import SHORT_PROMPTS, RequestSpec

pytestmark = pytest.mark.slow


async def run(name: str, tmp_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    d = await run_experiment(name, "smoke", tmp_path)
    assert d.name.endswith(EXPERIMENTS[name])
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    assert meta["completed"] and meta["gateway_configs"]
    return json.loads((d / "summary.json").read_text(encoding="utf-8")), read_jsonl(d / "requests.jsonl.gz"), meta


async def test_exp1_scheduling(tmp_path: Path) -> None:
    s, rows, _ = await run("exp1", tmp_path)
    assert {(c["scenario"], c["policy"]) for c in s["cells"]} == {
        (a, b) for a in ("one_slot", "two_slots", "saturated") for b in ("fifo", "least_loaded", "resource_aware")}

    def sent(scenario: str, policy: str) -> list[int]:
        return [r["max_tokens"] for r in sorted(rows, key=lambda r: r["i"])
                if r.get("scenario") == scenario and r["policy"] == policy]
    assert sent("one_slot", "fifo") == sent("one_slot", "least_loaded") == sent("one_slot", "resource_aware")
    ok = [r for r in rows if r["outcome"] == "success"]
    assert ok and all(r["server"]["worker_id"] and r["server"]["queue_wait_s"] >= 0 for r in ok)
    assert all(0 < c["utilisation"] <= 1.05 for c in s["cells"])


async def test_exp2_concurrency(tmp_path: Path) -> None:
    s, _, _ = await run("exp2", tmp_path)
    cells = {(c["deployment"], c["clients"]): c for c in s["cells"]}
    assert cells["1x1", 1]["success_rate"] == 1.0
    assert cells["1x1", 24]["error_codes"].get("queue_full", 0) > 0  # 24 clients > 1 slot + 16 places
    assert cells["2x1", 24]["throughput_rps"] > cells["1x1", 24]["throughput_rps"]


async def test_exp3_lifecycle(tmp_path: Path) -> None:
    s, _, _ = await run("exp3", tmp_path)
    assert s["all_worker_processes_gone"] and s["load_unload"]["load_s"]["n"] == 2
    r = s["replacement"]
    assert r["all_succeeded"] and r["during"]["requests"] > 0
    assert r["during"]["success_rate"] == r["outside"]["success_rate"] == 1.0


async def test_exp4_failures(tmp_path: Path) -> None:
    s, _, _ = await run("exp4", tmp_path)
    assert s["worker_kill"]["kills"] == 1 and 0 <= s["worker_kill"]["detection_s"]["max"] < s["worker_kill"]["recovery_s"]["max"]
    for fault, code in (("worker_hang", "worker_timeout"), ("crash_retry", "worker_failed")):
        assert s[fault]["before_first_token"]["outcomes"] == {"success": 1}
        assert s[fault]["before_first_token"]["attempts"]["max"] == 2
        assert s[fault]["mid_stream"]["codes"] == {code: 1}
        assert s[fault]["mid_stream"]["attempts"]["max"] == 1  # never retried once output has been sent
    assert s["invalid_checkpoint"]["codes"] == {"model_invalid": 1}
    assert s["invalid_checkpoint"]["worker_processes_started"] == 0 and s["invalid_checkpoint"]["other_model_still_serves"]
    assert s["load_failure"]["load"]["codes"] == {"model_load_failed": 1}
    assert s["load_failure"]["replace"]["codes"] == {"model_replace_failed": 1}
    assert s["load_failure"]["replace"]["other_requests_ok"]
    q = s["queue_saturation"]
    assert set(q["outcomes"]) == {"success", "rejected"} and q["error_codes"] == {"queue_full": q["outcomes"]["rejected"]}
    m = s["malformed_requests"]
    assert m["completed_by_a_worker"] == 0 and m["next_request"] == "success"
    assert all(set(c["statuses"]) <= {"400", "404"} for c in m["cases"].values())
    c = s["client_cancellation"]
    assert c["running"]["slot_released_after_s"]["max"] < 2  # 200 tokens would take 4 s
    assert c["queued"]["before_other_finished"] and c["queued"]["other_request_unaffected"]


async def test_exp5_streaming(tmp_path: Path) -> None:
    s, _, _ = await run("exp5", tmp_path)
    assert all(g["gap_ms"]["n"] > 0 and g["ttft_s"]["p50"] < g["latency_s"]["p50"] for g in s["grid"])
    assert s["delivery"]["streamed"]["first_output_s"]["p50"] < s["delivery"]["not_streamed"]["first_output_s"]["p50"]
    assert s["connection"]["httpx_new_client"]["outside_server_s"]["p50"] > s["connection"]["harness"]["outside_server_s"]["p50"]
    assert s["disconnect"]["cancelled_in_worker"] == s["disconnect"]["n"]
    assert s["disconnect"]["tokens_generated"]["max"] < 200


async def test_exp6_admission(tmp_path: Path) -> None:
    s, rows, _ = await run("exp6", tmp_path)
    cells = {(c["arm"], c["load_factor"]): c for c in s["overload"]["cells"]}
    assert cells["unprotected", 3.0]["outcomes"].get("rejected", 0) == 0
    assert cells["admission", 3.0]["error_codes"].get("overloaded", 0) > 0
    assert cells["admission", 3.0]["waiting"]["max"] < cells["unprotected", 3.0]["waiting"]["max"]
    assert all(r["ttft_s"] >= 0 for r in rows if r["outcome"] == "success" and r["ttft_s"] is not None)
    if not s["memory"]["skipped"]:  # the ballast needs free memory, so this part depends on the host
        assert s["memory"]["arms"]["without"]["outcomes"].get("rejected", 0) == 0


async def test_harness_reports_a_refused_model_load_at_once(tmp_path: Path) -> None:
    # Used to wait for the whole start timeout and then say only "not ready in time".
    gw = Gateway(tmp_path / "gw", {"models": [{"id": "forge-tiny", "version": "1.0.0", "backend": "fake"}],
                                   "admission": {"min_available_memory_mb": 10**9}})
    t0 = time.perf_counter()
    with pytest.raises(LoadRejected, match="below the 1000000000 MB floor"):
        async with gw:
            pass
    assert time.perf_counter() - t0 < 30


async def test_real_model_produces_exactly_the_requested_number_of_tokens(tmp_path: Path) -> None:
    # The smoke profile uses the fake backend, so it did not notice when the real one ignored this option.
    model = {"id": "forge-tiny", "version": "1.0.0", "backend": "pytorch", "replicas": 1, "torch_threads": 1}
    cfg = {"admission": {"enabled": False}}
    async with Gateway(tmp_path / "a", cfg | {"models": [model | {"backend_options": {"ignore_stop_tokens": True}}]}) as gw:
        async with LoadClient(gw.url, gw.headers) as http:
            rs = [await send(http, RequestSpec(i, p, n), time.perf_counter())
                  for i, (p, n) in enumerate(itertools.product(SHORT_PROMPTS, (16, 48, 128)))]
        assert [r["completion_tokens"] for r in rs] == [r["max_tokens"] for r in rs]
        Context.check_output_lengths(gw, rs)
        with pytest.raises(WrongWorkload, match="1 of 1 requests"):
            Context.check_output_lengths(gw, [rs[0] | {"completion_tokens": 7}])
