"""Multi-process tests: real worker processes behind the real gateway.

Most tests use the fake backend inside the workers (no torch import, fast
start-up, deterministic faults). One test runs the PyTorch backend.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import httpx
import psutil
import pytest

from apps.gateway.app import create_app
from forge_core.config import (
    AdmissionConfig,
    RegistryConfig,
    ReliabilityConfig,
    RestartPolicyConfig,
    RoutingConfig,
    SchedulerConfig,
    ServedModel,
    WorkersConfig,
    resolve_paths,
)
from tests.helpers import ADMIN, AUTH, chat_body, make_config, make_tiny_artifact, parse_sse, serve, wait_until

pytestmark = pytest.mark.slow


def workers_app(tmp_path: Path, *, replicas: int = 1, options: dict | None = None, backend: str = "fake",
                model_id: str = "fake", max_waiting: int = 8, max_restarts: int = 2, sched: dict | None = None,
                admission: AdmissionConfig | None = None, aliases: dict | None = None,
                reliability: dict | None = None, **wkw):
    root = tmp_path / "ckpt"
    if not (root / model_id / "1.0.0").exists():
        make_tiny_artifact(root, model_id, "1.0.0")
    cfg = make_config(checkpoint_root=root, max_waiting=max_waiting, model_id=model_id)
    cfg.models = [ServedModel(id=model_id, version="1.0.0", backend=backend, replicas=replicas,
                              max_concurrency=1, torch_threads=1, backend_options=options or {})]
    cfg.registry = RegistryConfig(db_path=tmp_path / "registry.db")
    cfg.workers = WorkersConfig(
        **({"heartbeat_interval_s": 0.2, "heartbeat_timeout_s": 2.0, "startup_timeout_s": 20.0,
            "shutdown_grace_s": 2.0, "drain_timeout_s": 10.0, "log_dir": tmp_path / "logs",
            "restart": RestartPolicyConfig(max_restarts=max_restarts, window_s=60, backoff_initial_s=0.1,
                                           backoff_max_s=0.5)} | wkw))
    cfg.execution.mode = "workers"
    cfg.scheduler = SchedulerConfig(**({"max_queue_per_model": max_waiting} | (sched or {})))
    # Deterministic tests: the host's real memory/CPU must not cause rejections
    # (of requests *or* model loads) unless a test configures admission explicitly.
    cfg.admission = admission or AdmissionConfig(enabled=False)
    cfg.routing = RoutingConfig(aliases=aliases or {})
    cfg.reliability = ReliabilityConfig(**(reliability or {}))
    resolve_paths(cfg, tmp_path)
    return create_app(cfg)


def workers(url: str) -> list[dict]:
    return httpx.get(f"{url}/admin/workers", headers=ADMIN).json()["workers"]


def wait_ready(url: str, timeout: float = 30) -> None:
    assert wait_until(lambda: httpx.get(f"{url}/ready").status_code == 200, timeout), workers(url)


def alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


# --------------------------------------------------------------------------- basics
def test_workers_start_serve_and_log(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, replicas=2, options={"n_tokens": 3})) as url:
        wait_ready(url)
        ws = workers(url)
        assert sorted(w["state"] for w in ws) == ["READY", "READY"]
        assert all(alive(w["pid"]) for w in ws)
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH)
        assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "t0 t1 t2"
        ev = parse_sse(httpx.post(f"{url}/v1/chat/completions", json=chat_body(stream=True), headers=AUTH).text)
        assert ev[-1] == "[DONE]"
        models = httpx.get(f"{url}/admin/models", headers=ADMIN).json()["models"]
        assert models[0]["model_id"] == "fake" and models[0]["runtime"]["state"] == "ready"
        assert models[0]["status"] == "validated"
    lines = (tmp_path / "logs" / "fake-0.log").read_text(encoding="utf-8").strip().splitlines()
    assert any(json.loads(line).get("worker_id") == "fake-0" for line in lines if line.startswith("{"))


def test_requests_spread_across_replicas_within_limits(tmp_path: Path) -> None:
    # 1 s per request (20 x 0.05 s): long enough that 6 requests overlap even when
    # starting each client takes the better part of a second on a loaded host.
    with serve(workers_app(tmp_path, replicas=2, options={"n_tokens": 20, "delay": 0.05})) as url:
        wait_ready(url)
        codes: list[int] = []

        def call() -> None:
            codes.append(httpx.post(f"{url}/v1/chat/completions", json=chat_body(max_tokens=20), headers=AUTH,
                                    timeout=30).status_code)

        ts = [threading.Thread(target=call) for _ in range(6)]
        [t.start() for t in ts]
        saw_queue = wait_until(lambda: httpx.get(f"{url}/admin/queue", headers=ADMIN).json()["models"][0]
                               ["waiting"] > 0, timeout=5, interval=0.01)
        [t.join() for t in ts]
        assert codes == [200] * 6
        assert saw_queue, "with 6 requests and 2 single-slot workers some must wait"
        done = {w["worker_id"]: w["completed_requests"] for w in workers(url)}
        assert sum(done.values()) == 6 and min(done.values()) >= 1, done


def test_admin_requires_admin_scope(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path)) as url:
        assert httpx.get(f"{url}/admin/workers", headers=AUTH).status_code == 403
        assert httpx.get(f"{url}/admin/workers").status_code == 401


# --------------------------------------------------------------------------- failures
def test_worker_crash_mid_stream_detected_and_restarted(tmp_path: Path) -> None:
    app = workers_app(tmp_path, options={"n_tokens": 20, "delay": 0.02, "crash_after_tokens": 3})
    with serve(app) as url:
        wait_ready(url)
        old_pid = workers(url)[0]["pid"]
        t0 = time.perf_counter()
        ev = parse_sse(httpx.post(f"{url}/v1/chat/completions", json=chat_body("__crash__", stream=True),
                                  headers=AUTH, timeout=30).text)
        detect_s = time.perf_counter() - t0
        assert ev[-1]["error"]["code"] == "worker_failed"  # partial stream ends in an error, never retried
        assert sum(1 for e in ev if isinstance(e, dict) and e.get("choices")) >= 3  # tokens before the crash
        assert detect_s < 3.0
        assert wait_until(lambda: workers(url)[0]["state"] == "READY" and workers(url)[0]["restarts"] == 1, 20)
        w = workers(url)[0]
        assert w["pid"] != old_pid and not alive(old_pid)
        assert "exit" in (w["last_error"] or "") or "connection" in (w["last_error"] or "")
        assert httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH).status_code == 200


def test_inference_error_keeps_worker(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path)) as url:
        wait_ready(url)
        pid = workers(url)[0]["pid"]
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body("__fail__"), headers=AUTH)
        assert r.status_code == 500 and r.json()["error"]["code"] == "backend_error"
        assert workers(url)[0]["pid"] == pid and workers(url)[0]["state"] == "READY"
        assert httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH).status_code == 200


def test_restart_budget_exhausted_stops_without_loop(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, options={"crash_on_load": True}, max_restarts=2)) as url:
        assert wait_until(lambda: workers(url)[0]["state"] == "STOPPED", 30)
        w = workers(url)[0]
        assert w["incarnation"] == 3 and w["restarts"] == 2  # 1 start + 2 restarts, then stop
        time.sleep(1.0)
        assert workers(url)[0]["incarnation"] == 3  # stays stopped
        assert httpx.get(f"{url}/ready").status_code == 503
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH)
        assert r.status_code == 503


def test_load_failure_not_retried(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, options={"fail_load": True})) as url:
        assert wait_until(lambda: workers(url)[0]["state"] == "STOPPED", 20)
        w = workers(url)[0]
        assert w["incarnation"] == 1 and "injected load failure" in w["last_error"]
        httpx.post(f"{url}/admin/models/fake/unload", json={"wait": True}, headers=ADMIN)
        r = httpx.post(f"{url}/admin/models/fake/load", json={"wait": True}, headers=ADMIN, timeout=30)
        assert r.status_code == 503 and r.json()["error"]["code"] == "model_load_failed"


def test_startup_timeout(tmp_path: Path) -> None:
    app = workers_app(tmp_path, options={"load_delay": 5.0}, max_restarts=0, startup_timeout_s=1.0)
    with serve(app) as url:
        assert wait_until(lambda: workers(url)[0]["state"] == "STOPPED", 15)
        assert "startup timeout" in workers(url)[0]["last_error"]


def test_hung_worker_detected_by_missing_heartbeats(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, heartbeat_timeout_s=1.0)) as url:
        wait_ready(url)
        pid = workers(url)[0]["pid"]
        proc = psutil.Process(pid)
        proc.suspend()  # a frozen process: alive, connected, but silent
        try:
            assert wait_until(lambda: workers(url)[0]["restarts"] == 1, 15)
            assert "no heartbeat" in workers(url)[0]["last_error"]
            assert wait_until(lambda: not alive(pid), 10)
        finally:
            if alive(pid):
                proc.kill()
        assert wait_until(lambda: workers(url)[0]["state"] == "READY", 20)
        assert httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH).status_code == 200


def test_client_disconnect_cancels_on_worker(tmp_path: Path) -> None:
    app = workers_app(tmp_path, options={"n_tokens": 200, "delay": 0.1}, max_waiting=0)
    with serve(app) as url:
        wait_ready(url)
        with httpx.Client(timeout=30) as c:
            with c.stream("POST", f"{url}/v1/chat/completions", headers=AUTH,
                          json=chat_body(stream=True, max_tokens=60)) as r:
                assert r.status_code == 200
                lines = r.iter_lines()
                for _ in range(3):
                    next(lines)
        # 60 tokens would take ~6 s; the slot must free long before that
        assert wait_until(lambda: workers(url)[0]["active_requests"] == 0, 3)
        assert workers(url)[0]["state"] == "READY"
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(max_tokens=2), headers=AUTH)
        assert r.status_code == 200


# --------------------------------------------------------------------------- admin lifecycle
def test_admin_load_unload_idempotent_and_no_orphans(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, replicas=0)) as url:
        assert workers(url) == []
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH)
        assert r.status_code == 503 and r.json()["error"]["code"] == "model_not_loaded"

        r1 = httpx.post(f"{url}/admin/models/fake/load", json={"wait": True, "replicas": 2}, headers=ADMIN,
                        timeout=30)
        assert r1.status_code == 200 and r1.json()["result"] == "loaded"
        r2 = httpx.post(f"{url}/admin/models/fake/load", headers=ADMIN)
        assert r2.status_code == 200 and r2.json()["result"] == "already_loaded"
        assert len(workers(url)) == 2
        pids = [w["pid"] for w in workers(url)]
        assert httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH).status_code == 200

        u1 = httpx.post(f"{url}/admin/models/fake/unload", json={"wait": True}, headers=ADMIN, timeout=30)
        assert u1.status_code == 200 and u1.json()["result"] == "unloaded"
        u2 = httpx.post(f"{url}/admin/models/fake/unload", headers=ADMIN)
        assert u2.status_code == 200 and u2.json()["result"] == "not_loaded"
        assert workers(url) == []
        assert wait_until(lambda: not any(alive(p) for p in pids), 10)

        assert httpx.post(f"{url}/admin/models/nope/load", headers=ADMIN).json()["error"]["code"] == "model_not_found"
        assert httpx.post(f"{url}/admin/models/Bad_ID/load", headers=ADMIN).status_code == 400
        r = httpx.post(f"{url}/admin/models/fake/load", json={"version": "9.9.9"}, headers=ADMIN)
        assert r.status_code == 404
        r = httpx.post(f"{url}/admin/models/fake/load", json={"replicas": 9}, headers=ADMIN)
        assert r.status_code == 409 and r.json()["error"]["code"] == "worker_limit"


def test_unload_drains_in_flight_request(tmp_path: Path) -> None:
    # 40 tokens x 0.1 s: the drain must still be in progress when the test looks at it, even on a busy host.
    with serve(workers_app(tmp_path, options={"n_tokens": 40, "delay": 0.1})) as url:
        wait_ready(url)
        result: dict = {}

        def stream() -> None:
            result["events"] = parse_sse(httpx.post(f"{url}/v1/chat/completions", headers=AUTH, timeout=30,
                                                    json=chat_body(stream=True, max_tokens=40)).text)

        def first_state() -> str | None:
            ws = workers(url)  # one snapshot per check: the list can empty between two calls
            return ws[0]["state"] if ws else None

        t = threading.Thread(target=stream)
        t.start()
        assert wait_until(lambda: workers(url)[0]["active_requests"] == 1, 5)
        u = httpx.post(f"{url}/admin/models/fake/unload", headers=ADMIN)
        assert u.status_code == 202 and u.json()["result"] == "unloading"
        assert wait_until(lambda: first_state() == "DRAINING", 3)
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH)
        assert r.status_code == 503  # no new work while draining
        t.join(30)
        ev = result["events"]
        assert ev[-1] == "[DONE]" and ev[-2]["choices"][0]["finish_reason"] == "length"
        assert wait_until(lambda: workers(url) == [], 10)


def test_gateway_shutdown_leaves_no_worker_processes(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, replicas=2)) as url:
        wait_ready(url)
        pids = [w["pid"] for w in workers(url)]
        assert all(alive(p) for p in pids)
    assert wait_until(lambda: not any(alive(p) for p in pids), 10)


# --------------------------------------------------------------------------- real backend
def test_pytorch_backend_in_worker_process(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, backend="pytorch", model_id="unit-model")) as url:
        wait_ready(url, timeout=60)
        w = workers(url)[0]
        assert w["load_s"] is not None and w["rss_mb"] > 50  # torch is really loaded in the worker
        body = chat_body("What color is the sky?", model="unit-model", stream=True, max_tokens=8, temperature=0)
        ev = parse_sse(httpx.post(f"{url}/v1/chat/completions", json=body, headers=AUTH, timeout=30).text)
        assert ev[-1] == "[DONE]"
        too_long = chat_body("word " * 80, model="unit-model", max_tokens=8)
        r = httpx.post(f"{url}/v1/chat/completions", json=too_long, headers=AUTH)
        assert r.status_code == 400 and r.json()["error"]["code"] == "context_length_exceeded"
