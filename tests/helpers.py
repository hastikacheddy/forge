"""Shared test helpers: config builders, a real uvicorn server running in a
background thread, SSE parsing, and tiny on-disk artifacts."""

from __future__ import annotations

import json
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import uvicorn
from pydantic import SecretStr

from backends.fake_backend import FakeBackend  # noqa: F401  (re-exported for tests)
from forge_core.config import AuthConfig, ForgeConfig, GatewayConfig, RateLimitConfig, ServedModel

CLIENT_KEY = "test-client-key"
ADMIN_KEY = "test-admin-key"
AUTH = {"Authorization": f"Bearer {CLIENT_KEY}"}
ADMIN = {"Authorization": f"Bearer {ADMIN_KEY}"}


def make_config(*, max_concurrency: int = 1, max_waiting: int = 8, rate_limit: RateLimitConfig | None = None,
                request_timeout_s: float = 30.0, checkpoint_root: Path = Path("."),
                model_id: str = "fake", version: str = "1.0.0", **extra) -> ForgeConfig:
    return ForgeConfig(
        checkpoint_root=checkpoint_root,
        models=[ServedModel(id=model_id, version=version, backend="fake", max_concurrency=max_concurrency)],
        gateway=GatewayConfig(max_waiting_per_model=max_waiting, request_timeout_s=request_timeout_s,
                              default_max_tokens=16),
        auth=AuthConfig(enabled=True, api_keys=[SecretStr(CLIENT_KEY)], admin_api_keys=[SecretStr(ADMIN_KEY)]),
        rate_limit=rate_limit or RateLimitConfig(enabled=False),
        **extra,
    )


def make_tiny_artifact(root: Path, model_id: str = "unit-model", version: str = "0.0.1") -> Path:
    from models.architecture.transformer import ForgeGPT, ModelConfig
    from models.registry.artifact import save_artifact
    from models.tokenizer.bpe import BPETokenizer
    from models.training.corpus import generate_documents

    tok = BPETokenizer.train("\n".join(generate_documents(3, 100)), vocab_size=320)
    cfg = ModelConfig(vocab_size=tok.vocab_size, context_length=64, d_model=32, n_layers=1, n_heads=2, d_ff=64)
    return save_artifact(root, model_id, version, ForgeGPT(cfg), tok, {"note": "random weights"})


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def serve(app) -> Iterator[str]:
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                           lifespan="on", log_config=None))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    deadline = time.time() + 30
    while not server.started:
        if time.time() > deadline or not t.is_alive():
            raise RuntimeError("test server failed to start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        t.join(timeout=30)


def parse_sse(text: str) -> list:
    events = []
    for block in text.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                payload = line[6:]
                events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def chat_body(content: str = "hello there", model: str = "fake", **kw) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": content}], **kw}


def wait_until(pred, timeout: float = 10.0, interval: float = 0.05) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(interval)
    return pred()
