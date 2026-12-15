"""The worker must free a request's slot before it announces the request's end."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from backends.fake_backend import FakeBackend
from workers.runtime.worker import WorkerRuntime


@pytest.mark.parametrize("text,terminal", [("hi", "done"), ("__fail__", "error"), ("word " * 80, "error")])
async def test_slot_is_free_when_terminal_message_is_sent(text: str, terminal: str) -> None:
    # The control plane may dispatch the next request as soon as it sees the terminal message;
    # a slot that is still occupied at that moment makes the worker refuse it (worker_busy).
    rt = WorkerRuntime("w", "127.0.0.1", 0, "token", 1.0)
    rt.backend = FakeBackend(n_tokens=2)
    rt.backend.load(Path("."))
    rt.pool = ThreadPoolExecutor(max_workers=1)
    finished: asyncio.Future = asyncio.get_running_loop().create_future()

    def send(msg: dict) -> None:
        if msg["type"] in ("done", "error"):
            finished.set_result((msg["type"], "r1" in rt.active))

    rt.send = send  # type: ignore[method-assign]
    rt.handle_generate({"req_id": "r1", "messages": [{"role": "user", "content": text}], "params": {"max_tokens": 2}})
    assert "r1" in rt.active
    assert await asyncio.wait_for(finished, 5) == (terminal, False)
    rt.pool.shutdown()
