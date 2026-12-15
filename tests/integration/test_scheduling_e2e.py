"""Scheduling, routing and admission through the gateway with real worker processes."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import httpx
import pytest

from forge_core.config import AdmissionConfig
from tests.helpers import ADMIN, AUTH, chat_body, parse_sse, serve, wait_until
from tests.integration.test_workers import wait_ready, workers_app

pytestmark = pytest.mark.slow


def _completion_order(url: str, plan: list[tuple[str, int]], blocker_s_tokens: int = 40) -> list[str]:
    """Occupy the only worker, enqueue ``plan`` (label, priority) in order, return completion order."""
    order: list[str] = []
    failures: list[str] = []  # reported by the main thread; an assert in a thread would be lost
    lock = threading.Lock()
    client = httpx.Client(timeout=60)  # shared: creating one per call is slow enough to distort the timing

    def call(label: str, prio: int, n: int) -> None:
        try:
            r = client.post(f"{url}/v1/chat/completions", json=chat_body(max_tokens=n), timeout=60,
                           headers=ADMIN | {"X-Forge-Priority": str(prio)})
            problem = None if r.status_code == 200 else f"{label}: {r.status_code} {r.text}"
        except httpx.HTTPError as e:
            problem = f"{label}: {e!r}"
        with lock:
            order.append(label) if problem is None else failures.append(problem)

    blocker = threading.Thread(target=call, args=("blocker", 5, blocker_s_tokens))
    blocker.start()
    assert wait_until(lambda: client.get(f"{url}/admin/workers", headers=ADMIN).json()["workers"][0]
                      ["active_requests"] == 1, 5)
    threads = []
    for i, (label, prio) in enumerate(plan):
        t = threading.Thread(target=call, args=(label, prio, 2))
        t.start()
        threads.append(t)
        assert wait_until(lambda: client.get(f"{url}/admin/queue", headers=ADMIN).json()["models"][0]
                          ["waiting"] == i + 1, 5)
    for t in [blocker, *threads]:
        t.join(60)
    assert not failures, (failures, client.get(f"{url}/admin/workers", headers=ADMIN).json())
    return order


@pytest.mark.parametrize("policy,expected", [
    ("priority", ["blocker", "high", "low1", "low2"]),
    ("fifo", ["blocker", "low1", "low2", "high"]),
])
def test_queue_order_follows_selected_policy(tmp_path: Path, policy: str, expected: list[str]) -> None:
    # The blocker (40 tokens x 0.1 s) keeps the only worker busy while the three requests are queued.
    app = workers_app(tmp_path, options={"n_tokens": 40, "delay": 0.1},
                      sched={"policy": policy, "priority": {"aging_s": 0}})
    with serve(app) as url:
        wait_ready(url)
        assert httpx.get(f"{url}/admin/scheduler", headers=ADMIN).json()["policy"] == policy
        assert _completion_order(url, [("low1", 1), ("low2", 1), ("high", 9)]) == expected


def test_policy_switch_via_admin_api(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, replicas=2)) as url:
        wait_ready(url)
        for name in ("fifo", "resource_aware", "priority", "least_loaded"):
            r = httpx.put(f"{url}/admin/scheduler", json={"policy": name}, headers=ADMIN)
            assert r.status_code == 200 and r.json()["policy"] == name
            assert httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH).status_code == 200
        assert httpx.put(f"{url}/admin/scheduler", json={"policy": "random"}, headers=ADMIN).status_code == 400
        assert httpx.put(f"{url}/admin/scheduler", json={"policy": "fifo"}, headers=AUTH).status_code == 403


def test_client_priority_is_clamped(tmp_path: Path) -> None:
    # Blocker: 40 tokens x 0.1 s = 4 s, so the second request is still queued when the test looks.
    app = workers_app(tmp_path, options={"n_tokens": 40, "delay": 0.1})
    with serve(app) as url:
        wait_ready(url)
        blocker = threading.Thread(target=lambda: httpx.post(f"{url}/v1/chat/completions", headers=AUTH,
                                                             json=chat_body(max_tokens=40), timeout=30))
        blocker.start()
        assert wait_until(lambda: httpx.get(f"{url}/admin/workers", headers=ADMIN).json()["workers"][0]
                          ["active_requests"] == 1, 5)
        t = threading.Thread(target=lambda: httpx.post(f"{url}/v1/chat/completions", json=chat_body(max_tokens=2),
                                                       headers=AUTH | {"X-Forge-Priority": "9"}, timeout=30))
        t.start()
        assert wait_until(lambda: httpx.get(f"{url}/admin/queue", headers=ADMIN).json()["models"][0]
                          ["waiting_by_priority"] == {"7": 1}, 5)
        blocker.join(30)
        t.join(30)
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH | {"X-Forge-Priority": "x"})
        assert r.status_code == 400


def test_queue_saturation_backpressure(tmp_path: Path) -> None:
    app = workers_app(tmp_path, options={"n_tokens": 10, "delay": 0.1}, max_waiting=2)
    with serve(app) as url:
        wait_ready(url)
        results: list[httpx.Response] = []
        lock = threading.Lock()

        def call() -> None:
            r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH, timeout=30)
            with lock:
                results.append(r)

        ts = [threading.Thread(target=call) for _ in range(6)]
        [t.start() for t in ts]
        [t.join(30) for t in ts]
        ok = [r for r in results if r.status_code == 200]
        rejected = [r for r in results if r.status_code == 503]
        assert len(ok) == 3 and len(rejected) == 3  # 1 running + 2 queued; the rest rejected at once
        for r in rejected:
            assert r.json()["error"]["code"] == "queue_full" and int(r.headers["retry-after"]) >= 1
        q = httpx.get(f"{url}/admin/queue", headers=ADMIN).json()["models"][0]
        assert q["rejected_total"] == 3 and q["waiting"] == 0


def test_deadline_while_queued(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, options={"n_tokens": 20, "delay": 0.1})) as url:
        wait_ready(url)
        blocker = threading.Thread(target=lambda: httpx.post(f"{url}/v1/chat/completions", headers=AUTH,
                                                             json=chat_body(max_tokens=20), timeout=30))
        blocker.start()
        assert wait_until(lambda: httpx.get(f"{url}/admin/workers", headers=ADMIN).json()["workers"][0]
                          ["active_requests"] == 1, 5)
        t0 = time.perf_counter()
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(stream=True), timeout=30,
                       headers=AUTH | {"X-Forge-Timeout": "0.3"})
        assert r.status_code == 504 and r.json()["error"]["code"] == "deadline_exceeded"
        assert time.perf_counter() - t0 < 1.5
        q = httpx.get(f"{url}/admin/queue", headers=ADMIN).json()["models"][0]
        assert q["waiting"] == 0 and q["expired_total"] == 1
        blocker.join(30)


@pytest.mark.parametrize("stream", [True, False])
def test_client_that_hangs_up_while_queued_leaves_the_queue(tmp_path: Path, stream: bool) -> None:
    # Found by benchmark experiment 4: the request used to stay queued until its turn came.
    app = workers_app(tmp_path, options={"n_tokens": 60, "delay": 0.05, "ctx": 512})
    with serve(app) as url, httpx.Client(timeout=60) as c:
        wait_ready(url)

        def queue() -> dict:
            return c.get(f"{url}/admin/queue", headers=ADMIN).json()["models"][0]
        blocker = threading.Thread(target=lambda: c.post(f"{url}/v1/chat/completions", headers=AUTH,
                                                         json=chat_body(max_tokens=60)))  # about 3 s
        blocker.start()
        assert wait_until(lambda: queue()["active"] == 1, 5)
        with httpx.Client(timeout=0.5) as impatient, pytest.raises(httpx.ReadTimeout):
            impatient.post(f"{url}/v1/chat/completions", headers=AUTH, json=chat_body(stream=stream))
        assert wait_until(lambda: queue()["waiting"] == 0, 1, 0.01)
        assert queue()["active"] == 1  # it left while the slot was still taken, so it never ran
        blocker.join(60)
        text = c.get(f"{url}/metrics").text
        assert 'forge_requests_total{model="fake",status="cancelled"} 1.0' in text
        assert 'forge_active_requests{model="fake"} 0.0' in text
        assert queue()["dispatched_total"] == 1


def test_routing_alias_pin_and_precheck(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, aliases={"default": "fake"})) as url:
        wait_ready(url)
        for model in ("default", "fake@1.0.0", "default@1.0.0"):
            r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(model=model), headers=AUTH)
            assert r.status_code == 200, (model, r.text)
            assert r.json()["model"] == model
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(model="fake@2.0.0"), headers=AUTH)
        assert r.status_code == 404 and r.json()["error"]["code"] == "model_version_not_deployed"
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(max_tokens=64), headers=AUTH)
        assert r.status_code == 400 and r.json()["error"]["code"] == "context_length_exceeded"


def test_admission_rejects_under_memory_pressure(tmp_path: Path) -> None:
    # Any real machine is above 1% memory use, so every request is under "pressure".
    adm = AdmissionConfig(min_available_memory_mb=0, max_memory_percent=1.0, max_cpu_percent=100,
                          worker_memory_estimate_mb=1)  # the model load itself must be admitted
    with serve(workers_app(tmp_path, admission=adm)) as url:
        wait_ready(url)
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(stream=True), headers=AUTH)
        assert r.status_code == 503 and r.json()["error"]["code"] == "resource_exhausted"
        assert int(r.headers["retry-after"]) >= 1
        res = httpx.get(f"{url}/admin/resources", headers=ADMIN).json()
        assert res["admission"]["rejected_total"] == {"memory_percent": 1}
        assert workers_active(url) == 0


def test_admission_max_in_flight(tmp_path: Path) -> None:
    adm = AdmissionConfig(min_available_memory_mb=0, max_memory_percent=100, max_cpu_percent=100, max_in_flight=1,
                          worker_memory_estimate_mb=1)
    # The first request runs ~4 s (40 tokens x 0.1 s), so it is still in flight when the second arrives.
    with serve(workers_app(tmp_path, replicas=2, options={"n_tokens": 40, "delay": 0.1}, admission=adm)) as url:
        wait_ready(url)
        t = threading.Thread(target=lambda: httpx.post(f"{url}/v1/chat/completions", headers=AUTH,
                                                       json=chat_body(max_tokens=40), timeout=30))
        t.start()
        assert wait_until(lambda: workers_active(url) == 1, 5)
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH)
        assert r.status_code == 503 and r.json()["error"]["code"] == "overloaded"  # a 2nd worker is free, but
        t.join(30)                                                                # the global cap is reached


def test_model_load_rejected_when_memory_insufficient(tmp_path: Path) -> None:
    adm = AdmissionConfig(min_available_memory_mb=10**9, max_memory_percent=100, max_cpu_percent=100)
    with serve(workers_app(tmp_path, replicas=0, admission=adm)) as url:
        r = httpx.post(f"{url}/admin/models/fake/load", json={"wait": True}, headers=ADMIN)
        assert r.status_code == 409 and r.json()["error"]["code"] == "insufficient_memory"
        assert httpx.get(f"{url}/admin/workers", headers=ADMIN).json()["workers"] == []


def test_rejected_startup_load_is_reported_by_ready(tmp_path: Path) -> None:
    adm = AdmissionConfig(min_available_memory_mb=10**9, max_memory_percent=100, max_cpu_percent=100)
    with serve(workers_app(tmp_path, admission=adm)) as url:
        r = httpx.get(f"{url}/ready")
        assert r.status_code == 503
        body = r.json()
        assert body["models"] == {"fake": "failed"} and body["errors"]["fake"].startswith("insufficient_memory")
        assert httpx.get(f"{url}/v1/models", headers=AUTH).json()["data"] == []


def test_resources_endpoint(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, replicas=2)) as url:
        wait_ready(url)
        assert wait_until(lambda: all(w["rss_mb"] for w in
                                      httpx.get(f"{url}/admin/resources", headers=ADMIN).json()["workers"]), 5)
        res = httpx.get(f"{url}/admin/resources", headers=ADMIN).json()
        s = res["system"]
        assert 0 < s["memory_available_mb"] <= s["memory_total_mb"] and isinstance(s["gpu_available"], bool)
        assert res["totals"]["workers"] == 2 and res["totals"]["models_loaded"] == 1
        assert res["totals"]["workers_rss_mb"] > 0
        assert set(res["admission"]["thresholds"]) >= {"min_available_memory_mb", "max_in_flight"}


def test_streaming_still_works_through_scheduler(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, options={"n_tokens": 3})) as url:
        wait_ready(url)
        ev = parse_sse(httpx.post(f"{url}/v1/chat/completions", json=chat_body(stream=True), headers=AUTH).text)
        assert ev[-1] == "[DONE]"
        q = httpx.get(f"{url}/admin/queue", headers=ADMIN).json()["models"][0]
        assert q["dispatched_total"] == 1 and q["ema_service_s"] is not None


def workers_active(url: str) -> int:
    return sum(w["active_requests"] for w in httpx.get(f"{url}/admin/workers", headers=ADMIN).json()["workers"])
