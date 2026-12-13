"""Gateway behaviour against a real uvicorn server and the in-process executor."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import httpx
import pytest

from apps.gateway.app import create_app
from backends.pytorch_backend.backend import PyTorchBackend
from forge_core.config import RateLimitConfig
from forge_core.execution.local import LocalExecutor
from models.architecture.transformer import ForgeGPT, ModelConfig
from models.registry.artifact import save_artifact
from models.tokenizer.bpe import BPETokenizer
from models.training.corpus import generate_documents
from tests.helpers import ADMIN_KEY, AUTH, FakeBackend, chat_body, make_config, parse_sse, serve


def build(backend: FakeBackend, **cfg_kw):
    cfg = make_config(**cfg_kw)
    return create_app(cfg, LocalExecutor(cfg, backend_factory=lambda spec: backend))


def assert_error(r: httpx.Response, status: int, code: str) -> dict:
    assert r.status_code == status, r.text
    body = r.json()
    assert body["error"]["code"] == code
    assert body["error"]["request_id"] == r.headers["x-request-id"]
    return body


# --------------------------------------------------------------------------- probes & auth
def test_health_ready_and_request_ids() -> None:
    with serve(build(FakeBackend())) as url:
        r1 = httpx.get(f"{url}/health")
        r2 = httpx.get(f"{url}/ready", headers={"X-Correlation-ID": "trace-42"})
        assert r1.status_code == 200 and r2.status_code == 200
        assert r2.json()["models"] == {"fake": "loaded"}
        assert r2.headers["x-correlation-id"] == "trace-42"
        assert r1.headers["x-request-id"] != r2.headers["x-request-id"]
        bad = httpx.get(f"{url}/health", headers={"X-Correlation-ID": "bad id with spaces"})
        assert bad.headers["x-correlation-id"] == bad.headers["x-request-id"]


def test_not_ready_when_model_load_fails() -> None:
    with serve(build(FakeBackend(fail_load=True))) as url:
        r = httpx.get(f"{url}/ready")
        assert r.status_code == 503 and r.json()["models"] == {"fake": "failed"}
        assert_error(httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH),
                     503, "model_unavailable")


def test_authentication() -> None:
    with serve(build(FakeBackend())) as url:
        assert_error(httpx.get(f"{url}/v1/models"), 401, "missing_api_key")
        assert_error(httpx.get(f"{url}/v1/models", headers={"Authorization": "Bearer nope"}), 401, "invalid_api_key")
        assert httpx.get(f"{url}/v1/models", headers=AUTH).status_code == 200
        assert httpx.get(f"{url}/v1/models", headers={"Authorization": f"Bearer {ADMIN_KEY}"}).status_code == 200


def test_list_models() -> None:
    with serve(build(FakeBackend())) as url:
        data = httpx.get(f"{url}/v1/models", headers=AUTH).json()
        assert data["object"] == "list"
        assert [m["id"] for m in data["data"]] == ["fake"]
        assert data["data"][0]["context_length"] == 64


def test_unknown_route_uses_error_schema() -> None:
    with serve(build(FakeBackend())) as url:
        assert_error(httpx.get(f"{url}/nope"), 404, "not_found")


# --------------------------------------------------------------------------- completions
def test_non_streaming_completion() -> None:
    with serve(build(FakeBackend(n_tokens=3))) as url:
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"] == {"role": "assistant", "content": "t0 t1 t2"}
        assert body["choices"][0]["finish_reason"] == "stop"
        assert body["usage"] == {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}


def test_max_tokens_gives_length_finish() -> None:
    with serve(build(FakeBackend(n_tokens=10))) as url:
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(max_tokens=2), headers=AUTH)
        assert r.json()["choices"][0]["finish_reason"] == "length"
        assert r.json()["usage"]["completion_tokens"] == 2


def test_streaming_completion_sse() -> None:
    with serve(build(FakeBackend(n_tokens=3))) as url:
        r = httpx.post(f"{url}/v1/chat/completions", headers=AUTH,
                       json=chat_body(stream=True, stream_options={"include_usage": True}))
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        ev = parse_sse(r.text)
        assert ev[-1] == "[DONE]"
        assert ev[0]["choices"][0]["delta"]["role"] == "assistant"
        content = "".join(e["choices"][0]["delta"].get("content", "") for e in ev[:-1] if e["choices"])
        assert content == "t0 t1 t2"
        finals = [e for e in ev[:-1] if e["choices"] and e["choices"][0]["finish_reason"]]
        assert finals[0]["choices"][0]["finish_reason"] == "stop"
        assert ev[-2]["usage"]["completion_tokens"] == 3
        assert all(e["id"] == ev[0]["id"] for e in ev[:-1])


@pytest.mark.parametrize("body,code", [
    ({"model": "fake"}, "invalid_request"),
    ({"model": "fake", "messages": []}, "invalid_request"),
    (chat_body(tools=[{"type": "function"}]), "invalid_request"),
    (chat_body(n=2), "invalid_request"),
    (chat_body(foo="bar"), "invalid_request"),
    (chat_body(temperature=5), "invalid_request"),
    ({"model": "fake", "messages": [{"role": "system", "content": "only system"}]}, "invalid_request"),
])
def test_validation_errors(body: dict, code: str) -> None:
    with serve(build(FakeBackend())) as url:
        assert_error(httpx.post(f"{url}/v1/chat/completions", json=body, headers=AUTH), 400, code)


def test_neutral_openai_fields_accepted() -> None:
    with serve(build(FakeBackend())) as url:
        r = httpx.post(f"{url}/v1/chat/completions", headers=AUTH,
                       json=chat_body(n=1, presence_penalty=0, frequency_penalty=0.0, user="u1"))
        assert r.status_code == 200, r.text


@pytest.mark.parametrize("stream", [False, True])
def test_unknown_model_is_404_even_when_streaming(stream: bool) -> None:
    with serve(build(FakeBackend())) as url:
        body = chat_body(stream=stream) | {"model": "missing"}
        assert_error(httpx.post(f"{url}/v1/chat/completions", json=body, headers=AUTH), 404, "model_not_found")


def test_context_length_exceeded() -> None:
    with serve(build(FakeBackend(ctx=16))) as url:
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body("word " * 20, max_tokens=4), headers=AUTH)
        assert_error(r, 400, "context_length_exceeded")


# --------------------------------------------------------------------------- protection
def test_rate_limit_returns_429_with_retry_after() -> None:
    app = build(FakeBackend(), rate_limit=RateLimitConfig(enabled=True, requests_per_minute=6, burst=2))
    with serve(app) as url:
        codes = [httpx.get(f"{url}/v1/models", headers=AUTH).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        r = httpx.get(f"{url}/v1/models", headers=AUTH)
        assert_error(r, 429, "rate_limited")
        assert int(r.headers["retry-after"]) >= 1


def test_overload_rejected_when_waiting_queue_full() -> None:
    backend = FakeBackend(n_tokens=50, delay=0.05)
    with serve(build(backend, max_concurrency=1, max_waiting=0)) as url:
        with httpx.Client(timeout=30) as c, c.stream("POST", f"{url}/v1/chat/completions", headers=AUTH,
                                                     json=chat_body(stream=True, max_tokens=40)) as first:
            next(first.iter_lines())  # occupying the only slot
            r = c.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH)
            assert_error(r, 503, "overloaded")
            assert "retry-after" in r.headers
        assert backend.max_active == 1


def test_concurrency_limit_queues_instead_of_overlapping() -> None:
    backend = FakeBackend(n_tokens=5, delay=0.02)
    results: list[int] = []
    with serve(build(backend, max_concurrency=1, max_waiting=8)) as url:
        def call() -> None:
            results.append(httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH,
                                      timeout=30).status_code)
        threads = [threading.Thread(target=call) for _ in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert results == [200] * 4
    assert backend.max_active == 1 and backend.completed == 4


def test_deadline_non_streaming_returns_504_and_cancels_backend() -> None:
    backend = FakeBackend(n_tokens=100, delay=0.05)
    with serve(build(backend)) as url:
        t0 = time.perf_counter()
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(max_tokens=60), timeout=30,
                       headers=AUTH | {"X-Forge-Timeout": "0.4"})
        assert_error(r, 504, "deadline_exceeded")
        assert time.perf_counter() - t0 < 2.0
        assert backend.cancelled.wait(2.0)


def test_deadline_mid_stream_sends_error_event() -> None:
    backend = FakeBackend(n_tokens=100, delay=0.05)
    with serve(build(backend)) as url:
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(stream=True, max_tokens=60), timeout=30,
                       headers=AUTH | {"X-Forge-Timeout": "0.4"})
        ev = parse_sse(r.text)
        assert ev[-1] != "[DONE]"
        assert ev[-1]["error"]["code"] == "deadline_exceeded"
        assert backend.cancelled.wait(2.0)


def test_invalid_timeout_header() -> None:
    with serve(build(FakeBackend())) as url:
        r = httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH | {"X-Forge-Timeout": "abc"})
        assert_error(r, 400, "invalid_request")


def test_client_disconnect_cancels_generation_and_frees_slot() -> None:
    backend = FakeBackend(n_tokens=200, delay=0.05, ctx=512)
    app = build(backend, max_concurrency=1, max_waiting=0)
    with serve(app) as url:
        with httpx.Client(timeout=30) as c:
            with c.stream("POST", f"{url}/v1/chat/completions", headers=AUTH,
                          json=chat_body(stream=True, max_tokens=150)) as r:
                assert r.status_code == 200
                lines = r.iter_lines()
                for _ in range(3):
                    next(lines)
            # leaving the block closes the connection mid-stream
        assert backend.cancelled.wait(3.0), "backend never observed cancellation"
        deadline = time.time() + 3
        while backend.active and time.time() < deadline:
            time.sleep(0.02)
        assert backend.active == 0
        # the slot is free again: max_waiting=0 would reject if it were still held
        backend.n_tokens, backend.delay = 2, 0.0
        assert httpx.post(f"{url}/v1/chat/completions", json=chat_body(), headers=AUTH).status_code == 200
        text = httpx.get(f"{url}/metrics").text
        assert 'forge_requests_total{model="fake",status="cancelled"} 1.0' in text
        assert 'forge_requests_total{model="fake",status="success"} 1.0' in text


def test_metrics_exposed() -> None:
    with serve(build(FakeBackend(n_tokens=3))) as url:
        httpx.post(f"{url}/v1/chat/completions", json=chat_body(stream=True), headers=AUTH)
        text = httpx.get(f"{url}/metrics").text
        for name in ("forge_requests_total", "forge_queue_wait_seconds", "forge_time_to_first_token_seconds",
                     "forge_inter_token_latency_seconds", "forge_inference_duration_seconds",
                     "forge_output_tokens_total"):
            assert name in text
        assert 'forge_output_tokens_total{model="fake"} 3.0' in text


# --------------------------------------------------------------------------- real model
def test_real_pytorch_backend_streams_through_gateway(tmp_path: Path) -> None:
    tok = BPETokenizer.train("\n".join(generate_documents(3, 100)), vocab_size=320)
    cfg_m = ModelConfig(vocab_size=tok.vocab_size, context_length=64, d_model=32, n_layers=1, n_heads=2, d_ff=64)
    save_artifact(tmp_path, "unit-model", "0.0.1", ForgeGPT(cfg_m), tok, {"note": "random weights"})
    cfg = make_config(checkpoint_root=tmp_path, model_id="unit-model", version="0.0.1")
    app = create_app(cfg, LocalExecutor(cfg, backend_factory=lambda s: PyTorchBackend(torch_threads=1)))
    with serve(app) as url:
        body = {"model": "unit-model", "messages": [{"role": "user", "content": "What color is the sky?"}],
                "stream": True, "max_tokens": 8, "temperature": 0}
        ev = parse_sse(httpx.post(f"{url}/v1/chat/completions", json=body, headers=AUTH, timeout=30).text)
        assert ev[-1] == "[DONE]"
        assert ev[-2]["choices"][0]["finish_reason"] in ("stop", "length")
        too_long = body | {"messages": [{"role": "user", "content": "word " * 80}], "stream": False}
        assert_error(httpx.post(f"{url}/v1/chat/completions", json=too_long, headers=AUTH),
                     400, "context_length_exceeded")
