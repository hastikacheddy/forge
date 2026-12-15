import asyncio
from pathlib import Path

import pytest

from backends.base import GenerationParams, Message
from forge_core.config import CircuitBreakerConfig, ForgeConfig, RegistryConfig, ReliabilityConfig
from forge_core.control_plane.control_plane import ControlPlane
from forge_core.errors import ForgeError
from forge_core.execution.base import ExecRequest, Finished, Started, TokenText
from forge_core.reliability.circuit_breaker import CircuitBreaker, CircuitOpen, CircuitState


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def breaker(**kw) -> tuple[CircuitBreaker, Clock]:
    c = Clock()
    return CircuitBreaker("m", CircuitBreakerConfig(**({"failure_threshold": 3, "open_s": 10} | kw)), c), c


def fail(b: CircuitBreaker, n: int = 1) -> None:
    for _ in range(n):
        b.on_failure(b.before_request(), "worker_failed")


def test_opens_after_consecutive_failures_only() -> None:
    b, _ = breaker()
    fail(b, 2)
    b.on_success(b.before_request())  # a success resets the streak
    fail(b, 2)
    assert b.state == CircuitState.CLOSED
    fail(b)
    assert b.state == CircuitState.OPEN and b.opened_total == 1


def test_open_rejects_with_retry_after_then_half_open_probe_closes() -> None:
    b, clock = breaker()
    fail(b, 3)
    clock.t += 4
    with pytest.raises(CircuitOpen) as e:
        b.before_request()
    assert e.value.code == "circuit_open" and e.value.status == 503 and e.value.retry_after_s == 6
    clock.t += 6
    probe = b.before_request()
    assert probe and b.state == CircuitState.HALF_OPEN
    with pytest.raises(CircuitOpen):  # only one probe at a time
        b.before_request()
    b.on_success(probe)
    assert b.state == CircuitState.CLOSED
    assert b.before_request() is False


def test_failed_probe_reopens() -> None:
    b, clock = breaker()
    fail(b, 3)
    clock.t += 10
    probe = b.before_request()
    b.on_failure(probe, "worker_timeout")
    assert b.state == CircuitState.OPEN and b.opened_total == 2
    with pytest.raises(CircuitOpen):
        b.before_request()


def test_neutral_outcome_frees_probe_without_deciding() -> None:
    b, clock = breaker()
    fail(b, 3)
    clock.t += 10
    b.on_neutral(b.before_request())  # e.g. the client cancelled the probe
    assert b.state == CircuitState.HALF_OPEN
    assert b.before_request() is True  # a new probe is allowed


def test_disabled_breaker_never_rejects() -> None:
    b, _ = breaker(enabled=False)
    fail(b, 10)
    assert b.state == CircuitState.CLOSED and b.before_request() is False


def test_snapshot_reports_half_open_when_due() -> None:
    b, clock = breaker()
    fail(b, 3)
    assert b.snapshot()["state"] == "open"
    clock.t += 11
    assert b.snapshot()["state"] == "half_open" and b.snapshot()["last_failure"] == "worker_failed"


# --------------------------------------------------------------------------- retry rule (scripted workers)
class ScriptedWorker:
    """Answers a ``generate`` with a fixed list of worker messages, so no timing is involved."""

    incarnation = 1

    def __init__(self, worker_id: str, script: list[tuple[str, dict]]) -> None:
        self.worker_id, self.script = worker_id, script
        self.active: dict[str, asyncio.Queue] = {}
        self.sent: list[dict] = []

    def send(self, msg: dict) -> bool:
        self.sent.append(msg)
        if msg["type"] == "generate":
            for item in self.script:
                self.active[msg["req_id"]].put_nowait(item)
        return True

    def release(self, wire_id: str) -> None:
        self.active.pop(wire_id, None)


STARTED = ("started", {"prompt_tokens": 4})
LOST = ("lost", {"message": "process exited"})
DONE = ("done", {"finish_reason": "stop", "prompt_tokens": 4, "completion_tokens": 1})


def tok(text: str) -> tuple[str, dict]:
    return "token", {"text": text}


async def run_scripts(tmp_path: Path, *scripts: list[tuple[str, dict]], max_retries: int = 1):
    cfg = ForgeConfig(checkpoint_root=tmp_path, registry=RegistryConfig(db_path=tmp_path / "r.db"),
                      reliability=ReliabilityConfig(max_retries=max_retries))
    cp = ControlPlane(cfg)
    workers = [ScriptedWorker(f"w{i}", s) for i, s in enumerate(scripts)]
    used: list[ScriptedWorker] = []

    async def acquire(model_id, wire_id, priority, deadline, q):  # noqa: ANN001, ANN202
        w = workers[len(used)]
        used.append(w)
        w.active[wire_id] = q
        return w

    cp.scheduler.acquire = acquire  # type: ignore[method-assign]
    req = ExecRequest("req_1", "m", [Message("user", "hi")], GenerationParams(max_tokens=8),
                      asyncio.get_running_loop().time() + 30)
    events, error = [], None
    try:
        async for ev in cp._execute(req, "m"):
            events.append(ev)
    except ForgeError as e:
        error = e
    finally:
        cp.registry.close()
    return events, error, used


async def test_retry_is_invisible_when_nothing_was_produced(tmp_path: Path) -> None:
    events, error, used = await run_scripts(tmp_path, [STARTED, LOST], [STARTED, tok("a"), DONE])
    assert error is None and len(used) == 2
    assert [type(e) for e in events] == [Started, TokenText, Finished]  # exactly one Started
    assert events[0].attempts == 2
    assert used[0].sent[0]["req_id"] != used[1].sent[0]["req_id"]  # late messages cannot be mixed up


async def test_never_retried_after_a_single_token(tmp_path: Path) -> None:
    events, error, used = await run_scripts(tmp_path, [STARTED, tok("a"), LOST], [STARTED, tok("b"), DONE],
                                            max_retries=3)
    assert error is not None and error.code == "worker_failed"
    assert len(used) == 1  # the second worker was never asked
    assert [e.text for e in events if isinstance(e, TokenText)] == ["a"]


async def test_retries_are_bounded(tmp_path: Path) -> None:
    events, error, used = await run_scripts(tmp_path, [LOST], [LOST], [STARTED, tok("a"), DONE], max_retries=1)
    assert error is not None and error.code == "worker_failed" and events == [] and len(used) == 2
