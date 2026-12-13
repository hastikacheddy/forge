import asyncio
import json
import struct
from pathlib import Path

import pytest

from forge_core.config import RestartPolicyConfig
from models.registry.registry import ModelInvalid, ModelNotRegistered, ModelRegistry, VersionConflict
from tests.helpers import make_tiny_artifact
from workers.protocols.framing import MAX_FRAME_BYTES, ProtocolError, encode_frame, read_frame
from workers.supervisor.state import InvalidTransition, RestartPolicy, StateMachine, WorkerState

S = WorkerState


# --------------------------------------------------------------------------- framing
def _reader(data: bytes) -> asyncio.StreamReader:
    r = asyncio.StreamReader()
    r.feed_data(data)
    r.feed_eof()
    return r


async def test_frame_roundtrip_multiple() -> None:
    msgs = [{"type": "token", "req_id": "r1", "text": "héllo 🚀"}, {"type": "done", "req_id": "r1"}]
    r = _reader(b"".join(encode_frame(m) for m in msgs))
    assert [await read_frame(r), await read_frame(r)] == msgs
    with pytest.raises(asyncio.IncompleteReadError):
        await read_frame(r)


async def test_frame_rejects_oversize_and_garbage() -> None:
    with pytest.raises(ProtocolError):
        await read_frame(_reader(struct.pack(">I", MAX_FRAME_BYTES + 1)))
    with pytest.raises(ProtocolError):
        await read_frame(_reader(struct.pack(">I", 3) + b"{x}"))
    body = json.dumps([1, 2]).encode()
    with pytest.raises(ProtocolError):
        await read_frame(_reader(struct.pack(">I", len(body)) + body))
    with pytest.raises(ProtocolError):
        encode_frame({"no": "type"})


async def test_truncated_frame_is_eof() -> None:
    frame = encode_frame({"type": "heartbeat"})
    with pytest.raises(asyncio.IncompleteReadError):
        await read_frame(_reader(frame[:-2]))


# --------------------------------------------------------------------------- state machine
def test_valid_lifecycle_path() -> None:
    seen = []
    sm = StateMachine(on_transition=lambda f, t, r: seen.append((f.value, t.value)))
    for to in (S.STARTING, S.READY, S.BUSY, S.READY, S.DRAINING, S.STOPPED, S.STARTING, S.UNHEALTHY,
               S.STARTING, S.READY, S.UNHEALTHY, S.STOPPED):
        sm.transition(to)
    assert len(seen) == 12 and len(sm.history) == 12


@pytest.mark.parametrize("path", [
    (S.READY,),                      # STOPPED -> READY skips startup
    (S.STARTING, S.BUSY),            # cannot be busy before ready
    (S.STARTING, S.READY, S.DRAINING, S.READY),  # draining is one-way
    (S.STARTING, S.READY, S.STARTING),            # must fail or stop first
    (S.STARTING, S.DRAINING),
])
def test_invalid_transitions_rejected(path: tuple) -> None:
    sm = StateMachine()
    with pytest.raises(InvalidTransition):
        for to in path:
            sm.transition(to)


# --------------------------------------------------------------------------- restart policy
class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_restart_budget_and_backoff() -> None:
    clock = Clock()
    p = RestartPolicy(RestartPolicyConfig(max_restarts=2, window_s=60, backoff_initial_s=1, backoff_max_s=3),
                      clock=clock)
    p.record_failure()
    assert p.allow_restart() and p.backoff_s() == 1
    p.record_failure()
    assert p.allow_restart() and p.backoff_s() == 2
    p.record_failure()
    assert not p.allow_restart()  # third failure inside the window: stop, no loop
    assert p.backoff_s() == 3  # capped
    clock.t += 61
    assert p.allow_restart() and p.recent_failures() == 0  # window slid past old failures


# --------------------------------------------------------------------------- registry
@pytest.fixture()
def reg(tmp_path: Path) -> ModelRegistry:
    make_tiny_artifact(tmp_path / "ckpt", "m1", "1.0.0")
    make_tiny_artifact(tmp_path / "ckpt", "m1", "1.10.0")
    make_tiny_artifact(tmp_path / "ckpt", "m1", "1.2.0")
    r = ModelRegistry(tmp_path / "reg.db", tmp_path / "ckpt")
    yield r
    r.close()


def test_register_is_idempotent_and_persistent(reg: ModelRegistry, tmp_path: Path) -> None:
    rec, created = reg.register("m1", "1.0.0")
    assert created and rec.status == "validated" and rec.parameter_count > 0 and len(rec.checksum) == 64
    rec2, created2 = reg.register("m1", "1.0.0")
    assert not created2 and rec2 == rec
    reg.close()
    reopened = ModelRegistry(tmp_path / "reg.db", tmp_path / "ckpt")
    assert reopened.get("m1", "1.0.0").checksum == rec.checksum
    reopened.close()


def test_resolve_picks_highest_validated_version(reg: ModelRegistry) -> None:
    for v in ("1.0.0", "1.2.0", "1.10.0"):
        reg.register("m1", v)
    assert reg.resolve("m1").version == "1.10.0"  # numeric, not lexicographic
    reg.set_status("m1", "1.10.0", "retired", "superseded")
    assert reg.resolve("m1").version == "1.2.0"
    with pytest.raises(ModelInvalid):
        reg.resolve("m1", "1.10.0")
    with pytest.raises(ModelNotRegistered):
        reg.resolve("nope")


def test_version_is_immutable(reg: ModelRegistry, tmp_path: Path) -> None:
    reg.register("m1", "1.0.0")
    make_tiny_artifact(tmp_path / "ckpt", "m1", "1.0.0")  # different random weights, same version
    with pytest.raises(VersionConflict):
        reg.register("m1", "1.0.0")


def test_corruption_after_registration_detected(reg: ModelRegistry) -> None:
    rec, _ = reg.register("m1", "1.0.0")
    with (reg.path_of(rec) / "model.pt").open("ab") as f:
        f.write(b"bitrot")
    with pytest.raises(ModelInvalid):
        reg.reverify(rec)
    assert reg.get("m1", "1.0.0").status == "invalid"


def test_register_rejects_bad_ids_and_missing_artifacts(reg: ModelRegistry) -> None:
    with pytest.raises(Exception):
        reg.register("../../etc", "1.0.0")
    with pytest.raises(ModelNotRegistered):
        reg.register("m1", "9.9.9")
