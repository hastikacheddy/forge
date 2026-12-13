"""Shared test helpers: a deterministic fake backend and a real uvicorn server
running in a background thread."""

from __future__ import annotations

import json
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

import uvicorn
from pydantic import SecretStr

from backends.base import (
    BackendModelInfo,
    ContextLengthExceeded,
    GenerationOutcome,
    GenerationParams,
    InferenceBackend,
    Message,
    ModelLoadError,
    PreparedPrompt,
    TokenOutput,
)
from forge_core.config import AuthConfig, ForgeConfig, GatewayConfig, RateLimitConfig, ServedModel

CLIENT_KEY = "test-client-key"
ADMIN_KEY = "test-admin-key"
AUTH = {"Authorization": f"Bearer {CLIENT_KEY}"}


class FakeBackend(InferenceBackend):
    """Emits tokens " t0", " t1", ... with an optional delay; records cancellation."""

    name = "fake"

    def __init__(self, n_tokens: int = 5, delay: float = 0.0, fail_load: bool = False, ctx: int = 64) -> None:
        self.n_tokens, self.delay, self.fail_load, self.ctx = n_tokens, delay, fail_load, ctx
        self._info: BackendModelInfo | None = None
        self.cancelled = threading.Event()
        self.completed = 0
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def load(self, artifact_path: Path) -> BackendModelInfo:
        if self.fail_load:
            raise ModelLoadError("injected load failure")
        self._info = BackendModelInfo("fake", "1.0.0", "fake", 0, self.ctx, 0)
        return self._info

    def unload(self) -> None:
        self._info = None

    @property
    def info(self) -> BackendModelInfo | None:
        return self._info

    def prepare_chat(self, messages: Sequence[Message], max_tokens: int) -> PreparedPrompt:
        n = sum(len(m.content.split()) for m in messages) + 2
        if n + max_tokens > self.ctx:
            raise ContextLengthExceeded(f"{n} + {max_tokens} > {self.ctx}")
        return PreparedPrompt(tuple(range(n)), n)

    def generate(self, prompt: PreparedPrompt, params: GenerationParams, cancel: threading.Event,
                 outcome: GenerationOutcome) -> Iterator[TokenOutput]:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            limit = min(self.n_tokens, params.max_tokens)
            for i in range(limit):
                if cancel.is_set():
                    self.cancelled.set()
                    outcome.finish_reason = "cancelled"
                    outcome.completion_tokens = i
                    return
                if self.delay:
                    time.sleep(self.delay)
                yield TokenOutput(i, f" t{i}")
            outcome.finish_reason = "length" if limit == params.max_tokens else "stop"
            outcome.completion_tokens = limit
            self.completed += 1
        finally:
            with self._lock:
                self.active -= 1


def make_config(*, max_concurrency: int = 1, max_waiting: int = 8, rate_limit: RateLimitConfig | None = None,
                request_timeout_s: float = 30.0, checkpoint_root: Path = Path("."),
                model_id: str = "fake", version: str = "1.0.0") -> ForgeConfig:
    return ForgeConfig(
        checkpoint_root=checkpoint_root,
        models=[ServedModel(id=model_id, version=version, backend="fake", max_concurrency=max_concurrency)],
        gateway=GatewayConfig(max_waiting_per_model=max_waiting, request_timeout_s=request_timeout_s,
                              default_max_tokens=16),
        auth=AuthConfig(enabled=True, api_keys=[SecretStr(CLIENT_KEY)], admin_api_keys=[SecretStr(ADMIN_KEY)]),
        rate_limit=rate_limit or RateLimitConfig(enabled=False),
    )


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
    deadline = time.time() + 20
    while not server.started:
        if time.time() > deadline or not t.is_alive():
            raise RuntimeError("test server failed to start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        t.join(timeout=15)


def parse_sse(text: str) -> list:
    events = []
    for block in text.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                payload = line[6:]
                events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def chat_body(content: str = "hello there", **kw) -> dict:
    return {"model": "fake", "messages": [{"role": "user", "content": content}], **kw}
