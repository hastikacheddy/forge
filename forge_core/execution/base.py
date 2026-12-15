"""Execution interface used by the gateway.

The gateway depends only on ``Executor``. Milestone 2 ships ``LocalExecutor``
(backends in the gateway process); Milestone 3 replaces it with the control
plane, which runs backends in supervised worker processes behind the same
interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import AsyncIterator, Protocol, Union

from backends.base import BackendModelInfo, GenerationParams, Message


@dataclass
class ExecRequest:
    request_id: str
    model: str
    messages: list[Message]
    params: GenerationParams
    deadline: float  # absolute, in the running loop's time() clock (monotonic)
    priority: int = 5  # 0 (lowest) .. 9 (highest); used by the priority scheduling policy


@dataclass(frozen=True)
class Started:
    """First event of a successful stream. Executors may emit it late (the
    worker-based executor waits for the first token, so that a request that
    fails before anything was produced can still be retried invisibly)."""

    prompt_tokens: int
    queue_wait_s: float
    exec_started_at: float | None = None  # time.perf_counter() when execution began, if known
    attempts: int = 1  # how many workers were tried (>1 after a retry)
    worker_id: str | None = None


@dataclass(frozen=True)
class TokenText:
    text: str


@dataclass(frozen=True)
class Finished:
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int


ExecEvent = Union[Started, TokenText, Finished]


@dataclass(frozen=True)
class ModelStatus:
    model_id: str
    state: str  # "loaded" | "failed" | "not_loaded"
    info: BackendModelInfo | None = None
    error: str | None = None
    extra: dict = field(default_factory=dict)


class Executor(Protocol):
    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    def ready(self) -> bool: ...
    def models(self) -> list[ModelStatus]: ...
    def stream(self, req: ExecRequest) -> AsyncIterator[ExecEvent]:
        """Async generator of events. Raises ``ForgeError`` subclasses.
        Closing the generator early cancels the generation."""
        ...
