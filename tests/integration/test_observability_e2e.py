"""Metrics and request tracing through the gateway with real worker processes."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Iterator

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families

from observability.logging.jsonlog import JsonFormatter
from tests.helpers import ADMIN, AUTH, chat_body, serve, wait_until
from tests.integration.test_workers import wait_ready, workers, workers_app

pytestmark = pytest.mark.slow


class Scrape:
    def __init__(self, url: str) -> None:
        self.text = httpx.get(f"{url}/metrics").text
        self.samples = [s for f in text_string_to_metric_families(self.text) for s in f.samples]

    def get(self, name: str, **labels: str) -> float:
        """Sum of all samples of ``name`` that carry ``labels``."""
        return sum(s.value for s in self.samples
                   if s.name == name and all(s.labels.get(k) == v for k, v in labels.items()))


@pytest.fixture
def gateway_logs() -> Iterator[list[dict]]:
    lines: list[dict] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(json.loads(self.format(record)))  # formatted in the emitting context, as in production

    h = Capture()
    h.setFormatter(JsonFormatter())
    root = logging.getLogger()
    old = root.level
    root.addHandler(h)
    root.setLevel(logging.INFO)
    yield lines
    root.removeHandler(h)
    root.setLevel(old)


def post(url: str, body: dict, **headers: str) -> httpx.Response:
    return httpx.post(f"{url}/v1/chat/completions", json=body, headers=AUTH | headers, timeout=30)


def test_queue_time_inference_time_and_utilisation(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, options={"n_tokens": 20, "delay": 0.1})) as url:
        wait_ready(url)
        s = Scrape(url)
        assert s.get("forge_model_load_duration_seconds_count", model="fake", version="1.0.0") == 1
        assert s.get("forge_worker_state", state="READY") == 1
        assert s.get("forge_worker_busy_slot_seconds_total") == 0
        ts = [threading.Thread(target=post, args=(url, chat_body(max_tokens=20)))]
        ts[0].start()
        assert wait_until(lambda: workers(url)[0]["active_requests"] == 1, 5)
        ts.append(threading.Thread(target=post, args=(url, chat_body(max_tokens=2))))
        ts[1].start()
        assert wait_until(lambda: Scrape(url).get("forge_queue_depth", model="fake") == 1, 5)
        [t.join(30) for t in ts]
        s = Scrape(url)
        assert s.get("forge_requests_total", model="fake", status="success") == 2
        assert s.get("forge_queue_depth") == 0 and s.get("forge_active_requests") == 0
        inference = s.get("forge_inference_duration_seconds_sum")
        busy = s.get("forge_worker_busy_slot_seconds_total")
        # 22 tokens x 0.1 s of work on one slot. The second request's wait must not leak into it.
        assert 2.1 <= inference < 3.5 and busy == pytest.approx(inference, abs=0.5)
        assert 0 < s.get("forge_queue_wait_seconds_sum") < 2.5
        assert s.get("forge_output_tokens_total") == 22
        assert s.get("forge_request_tokens_per_second_count") == 2
        assert wait_until(lambda: Scrape(url).get("forge_worker_memory_rss_bytes") > 2**20, 5)
        assert s.get("forge_system_memory_available_bytes") > 0


def test_failures_restarts_and_rejections_are_counted(tmp_path: Path) -> None:
    app = workers_app(tmp_path, options={"crash_after_tokens": 0}, reliability={"max_retries": 0})
    with serve(app) as url:
        wait_ready(url)
        assert Scrape(url).get("forge_worker_restarts_total") == 0
        assert post(url, chat_body("__crash__")).status_code == 503
        assert wait_until(lambda: Scrape(url).get("forge_worker_up") == 1
                          and Scrape(url).get("forge_worker_restarts_total") == 1, 15)
        post(url, chat_body(max_tokens=64))
        post(url, {"model": "fake"})  # schema violation
        for i in range(3):
            assert post(url, chat_body(model=f"made-up-{i}")).status_code == 404
        s = Scrape(url)
        assert s.get("forge_requests_total", model="fake", status="error") == 1  # a crash is a failure,
        assert s.get("forge_requests_total", model="fake", status="rejected") == 0  # not a rejection
        assert s.get("forge_model_load_duration_seconds_count") == 2
        assert s.get("forge_request_rejections_total", reason="context_length_exceeded") == 1
        assert s.get("forge_request_rejections_total", reason="invalid_request") == 1
        assert s.get("forge_request_rejections_total", reason="model_not_found") == 3
        # Client-chosen names share one label value.
        assert "made-up" not in s.text
        assert s.get("forge_requests_total", model="unknown", status="client_error") == 3


def test_every_lifecycle_stage_is_traceable_by_request_id(tmp_path: Path, gateway_logs: list[dict]) -> None:
    once = tmp_path / "once"
    once.mkdir()
    opts = {"n_tokens": 3, "crash_after_tokens": 0, "fault_once_dir": str(once)}
    secret = "my-private-prompt"
    with serve(workers_app(tmp_path, replicas=2, options=opts)) as url:
        wait_ready(url)
        r = post(url, chat_body(f"__crash__ {secret}"), **{"X-Correlation-ID": "trace-42"})
        assert r.status_code == 200
        rid = r.headers["x-request-id"]
        assert wait_until(lambda: sum(1 for x in gateway_logs
                                      if x.get("request_id") == rid and x.get("stage") == "finished") == 1, 5)
        assert httpx.get(f"{url}/admin/queue", headers=ADMIN).status_code == 200
    stages = [x["stage"] for x in gateway_logs if x.get("request_id") == rid and "stage" in x]
    # First attempt dies on one worker, the second succeeds on the other.
    assert [s for s in stages if s != "released"] == [
        "received", "routed", "admitted", "queued", "scheduled", "retry", "queued", "scheduled",
        "first_token", "completed", "finished"]
    assert "released" in stages
    done = next(x for x in gateway_logs if x.get("request_id") == rid and x.get("stage") == "finished")
    assert done["correlation_id"] == "trace-42" and done["attempts"] == 2 and done["status"] == "success"
    assert {"queue_wait_s", "inference_s", "ttft_s", "duration_s", "worker_id"} <= done.keys()

    worker_lines = [json.loads(x) for f in (tmp_path / "logs").glob("*.log")
                    for x in f.read_text(encoding="utf-8").splitlines() if x.startswith("{")]
    mine = [x for x in worker_lines if x.get("request_id") == rid]
    assert {x["attempt"] for x in mine if x["stage"] == "generating"} == {1, 2}
    end = [x for x in mine if x["stage"] == "generated"]
    assert len(end) == 1 and end[0]["worker_id"] == done["worker_id"] and end[0]["correlation_id"] == "trace-42"
    # Prompt and completion text never reach the logs.
    assert secret not in json.dumps(gateway_logs) + json.dumps(worker_lines)
