"""Reliability through the gateway with real worker processes: retries, execution
timeouts, stuck-worker recycling, circuit breaker and hot model replacement."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import httpx
import pytest

from models.registry.registry import ModelRegistry
from tests.helpers import ADMIN, AUTH, chat_body, make_tiny_artifact, parse_sse, serve, wait_until
from tests.integration.test_workers import wait_ready, workers, workers_app

pytestmark = pytest.mark.slow


def rel(url: str) -> dict:
    return httpx.get(f"{url}/admin/queue", headers=ADMIN).json()["models"][0]


def once_dir(tmp_path: Path) -> str:
    d = tmp_path / "once"
    d.mkdir(exist_ok=True)
    return str(d)


# --------------------------------------------------------------------------- retries
def test_retry_when_worker_dies_before_first_token(tmp_path: Path) -> None:
    opts = {"n_tokens": 3, "crash_after_tokens": 0, "fault_once_dir": once_dir(tmp_path)}
    with serve(workers_app(tmp_path, replicas=2, options=opts)) as url:
        wait_ready(url)
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body("__crash__", stream=True), headers=AUTH,
                       timeout=30)
        assert r.status_code == 200
        ev = parse_sse(r.text)
        # A normal, complete stream: exactly one role chunk, the tokens, a finish chunk, [DONE].
        assert ev[-1] == "[DONE]" and ev[-2]["choices"][0]["finish_reason"] == "stop"
        assert sum(1 for e in ev[:-1] if e["choices"][0]["delta"].get("role")) == 1
        assert "".join(e["choices"][0]["delta"].get("content", "") for e in ev[:-1]) == "t0 t1 t2"
        stats = rel(url)["reliability"]
        assert stats["retries_total"] == 1 and stats["retry_successes_total"] == 1
        # the crashed worker is restarted by the supervisor
        assert wait_until(lambda: sorted((w["restarts"], w["state"]) for w in workers(url))
                          == [(0, "READY"), (1, "READY")], 10)


def test_no_retry_once_tokens_were_sent(tmp_path: Path) -> None:
    # The delay lets the first token leave the worker before the hard exit; later ones may be lost with it.
    opts = {"n_tokens": 5, "delay": 0.2, "crash_after_tokens": 2, "fault_once_dir": once_dir(tmp_path)}
    with serve(workers_app(tmp_path, replicas=2, options=opts)) as url:
        wait_ready(url)
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body("__crash__", stream=True), headers=AUTH,
                       timeout=30)
        ev = parse_sse(r.text)
        content = "".join(e["choices"][0]["delta"].get("content", "") for e in ev if "choices" in e)
        assert content in ("t0", "t0 t1")  # only what left the worker before the crash
        assert ev[-1]["error"]["code"] == "worker_failed" and "[DONE]" not in ev
        assert rel(url)["reliability"]["retries_total"] == 0


def test_retries_can_be_disabled(tmp_path: Path) -> None:
    opts = {"crash_after_tokens": 0, "fault_once_dir": once_dir(tmp_path)}
    with serve(workers_app(tmp_path, replicas=2, options=opts, reliability={"max_retries": 0})) as url:
        wait_ready(url)
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body("__crash__"), headers=AUTH, timeout=30)
        assert r.status_code == 503 and r.json()["error"]["code"] == "worker_failed"


def test_inference_errors_are_not_retried(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, replicas=2)) as url:
        wait_ready(url)
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body("__fail__"), headers=AUTH, timeout=30)
        assert r.status_code == 500 and r.json()["error"]["code"] == "backend_error"
        assert rel(url)["reliability"]["retries_total"] == 0


# --------------------------------------------------------------------------- execution timeouts
def test_stalled_worker_times_out_request_is_retried_and_worker_recycled(tmp_path: Path) -> None:
    opts = {"n_tokens": 3, "crash_after_tokens": 0, "fault_once_dir": once_dir(tmp_path)}
    relcfg = {"stall_timeout_s": 1.0, "cancel_grace_s": 1.0}
    with serve(workers_app(tmp_path, replicas=2, options=opts, reliability=relcfg)) as url:
        wait_ready(url)
        t0 = time.perf_counter()
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body("__hang__"), headers=AUTH, timeout=30)
        assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "t0 t1 t2"
        assert 1.0 <= time.perf_counter() - t0 < 5  # one stall period, then the retry
        # The hung worker ignores the cancel, so after cancel_grace_s it is killed and restarted.
        assert wait_until(lambda: rel(url)["reliability"]["cancel_recycles_total"] == 1, 5)
        stats = rel(url)["reliability"]
        assert stats["worker_timeouts_total"] == 1 and stats["retries_total"] == 1
        assert wait_until(lambda: sorted((w["restarts"], w["state"], w["active_requests"]) for w in workers(url))
                          == [(0, "READY", 0), (1, "READY", 0)], 10)
        hung = next(w for w in workers(url) if w["restarts"] == 1)
        assert "recycled" in hung["last_error"]


def test_stall_after_tokens_fails_without_retry(tmp_path: Path) -> None:
    opts = {"n_tokens": 5, "crash_after_tokens": 1, "fault_once_dir": once_dir(tmp_path)}
    relcfg = {"stall_timeout_s": 1.0, "cancel_grace_s": 1.0}
    with serve(workers_app(tmp_path, replicas=2, options=opts, reliability=relcfg)) as url:
        wait_ready(url)
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body("__hang__"), headers=AUTH, timeout=30)
        assert r.status_code == 503 and r.json()["error"]["code"] == "worker_timeout"
        assert rel(url)["reliability"]["retries_total"] == 0


# --------------------------------------------------------------------------- circuit breaker
def test_circuit_breaker_opens_on_repeated_failures_and_recovers(tmp_path: Path) -> None:
    relcfg = {"circuit_breaker": {"failure_threshold": 2, "open_s": 1.5}}
    with serve(workers_app(tmp_path, reliability=relcfg)) as url:
        wait_ready(url)
        post = lambda body: httpx.post(f"{url}/v1/chat/completions", json=body, headers=AUTH, timeout=30)  # noqa: E731
        assert post(chat_body(max_tokens=64)).status_code == 400  # client errors never count
        assert post(chat_body("__fail__")).status_code == 500
        assert rel(url)["circuit"]["state"] == "closed"
        assert post(chat_body("__fail__")).status_code == 500
        r = post(chat_body())
        assert r.status_code == 503 and r.json()["error"]["code"] == "circuit_open"
        assert 1 <= int(r.headers["retry-after"]) <= 2
        c = rel(url)["circuit"]
        assert c["state"] == "open" and c["opened_total"] == 1 and c["rejected_total"] == 1
        time.sleep(1.6)
        assert post(chat_body()).status_code == 200  # the half-open probe succeeds
        assert rel(url)["circuit"]["state"] == "closed"


# --------------------------------------------------------------------------- hot replacement
def register_v2(tmp_path: Path) -> None:
    make_tiny_artifact(tmp_path / "ckpt", "fake", "2.0.0")
    reg = ModelRegistry(tmp_path / "registry.db", tmp_path / "ckpt")
    try:
        reg.register("fake", "2.0.0")
    finally:
        reg.close()


def test_hot_replace_without_failed_requests(tmp_path: Path) -> None:
    app = workers_app(tmp_path, options={"n_tokens": 20, "delay": 0.05})
    with serve(app) as url:
        wait_ready(url)
        register_v2(tmp_path)
        # A long stream already running on the old version must finish there.
        long: dict = {}
        t_long = threading.Thread(target=lambda: long.update(r=httpx.post(
            f"{url}/v1/chat/completions", json=chat_body(stream=True, max_tokens=20), headers=AUTH, timeout=60)))
        t_long.start()
        assert wait_until(lambda: workers(url)[0]["active_requests"] == 1, 5)
        # Clients keep sending requests throughout the switch.
        codes: list[int] = []
        stop = threading.Event()

        def client() -> None:
            with httpx.Client(timeout=60) as c:
                while not stop.is_set():
                    codes.append(c.post(f"{url}/v1/chat/completions", json=chat_body(max_tokens=3),
                                        headers=AUTH).status_code)

        clients = [threading.Thread(target=client) for _ in range(2)]
        [c.start() for c in clients]
        r = httpx.post(f"{url}/admin/models/fake/replace", json={"version": "2.0.0"}, headers=ADMIN, timeout=60)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["result"] == "replaced" and body["from_version"] == "1.0.0" and body["to_version"] == "2.0.0"
        time.sleep(0.5)  # some requests after the switch
        stop.set()
        [c.join(30) for c in clients]
        t_long.join(30)
        assert codes and set(codes) == {200}, codes
        ev = parse_sse(long["r"].text)
        assert ev[-1] == "[DONE]" and ev[-2]["choices"][0]["finish_reason"] == "length"
        # Only the new version remains; pins follow the deployed version.
        assert wait_until(lambda: [(w["version"], w["state"]) for w in workers(url)] == [("2.0.0", "READY")], 15)
        models = httpx.get(f"{url}/v1/models", headers=AUTH).json()["data"]
        assert [(m["id"], m["version"]) for m in models] == [("fake", "2.0.0")]
        assert httpx.post(f"{url}/v1/chat/completions", json=chat_body(model="fake@2.0.0"),
                          headers=AUTH).status_code == 200
        assert httpx.post(f"{url}/v1/chat/completions", json=chat_body(model="fake@1.0.0"),
                          headers=AUTH).status_code == 404


def test_failed_replace_keeps_old_version_serving(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path, options={"fail_load_version": "2.0.0"})) as url:
        wait_ready(url)
        register_v2(tmp_path)
        r = httpx.post(f"{url}/admin/models/fake/replace", json={"version": "2.0.0"}, headers=ADMIN, timeout=60)
        assert r.status_code == 503 and r.json()["error"]["code"] == "model_replace_failed"
        assert "1.0.0 is still serving" in r.json()["error"]["message"]
        assert [(w["version"], w["state"]) for w in workers(url)] == [("1.0.0", "READY")]
        assert httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH).status_code == 200
        entry = next(m for m in httpx.get(f"{url}/admin/models", headers=ADMIN).json()["models"]
                     if m["version"] == "1.0.0")
        assert entry["runtime"]["state"] == "ready" and entry["last_replacement"]["result"] == "failed"


def test_replace_preconditions(tmp_path: Path) -> None:
    with serve(workers_app(tmp_path)) as url:
        wait_ready(url)
        register_v2(tmp_path)
        same = httpx.post(f"{url}/admin/models/fake/replace", json={"version": "1.0.0"}, headers=ADMIN)
        assert same.status_code == 200 and same.json()["result"] == "already_deployed"
        assert httpx.post(f"{url}/admin/models/fake/replace", json={"version": "9.9.9"},
                          headers=ADMIN).status_code == 404
        assert httpx.post(f"{url}/admin/models/fake/replace", json={"version": "../x"},
                          headers=ADMIN).status_code == 400
        assert httpx.post(f"{url}/admin/models/fake/replace", json={"version": "2.0.0"},
                          headers=AUTH).status_code == 403
        conflict = httpx.post(f"{url}/admin/models/fake/load", json={"version": "2.0.0"}, headers=ADMIN)
        assert conflict.status_code == 409 and "/replace" in conflict.json()["error"]["message"]
        httpx.post(f"{url}/admin/models/fake/unload", json={"wait": True}, headers=ADMIN, timeout=30)
        r = httpx.post(f"{url}/admin/models/fake/replace", json={"version": "2.0.0"}, headers=ADMIN)
        assert r.status_code == 409 and r.json()["error"]["code"] == "model_not_deployed"
