"""Backend interface: the only contract between the orchestration layer and a
model implementation.

A backend owns tokenization, prompt formatting and token generation for one
loaded model. Methods are **synchronous and blocking**; callers (the
in-process executor now, worker processes later) run them off the event
loop. ``generate`` must poll ``cancel`` between tokens and stop promptly.

Planned adapters behind the same interface (not implemented): llama.cpp
(GGUF via its server or bindings), MLX (Apple silicon), vLLM (CUDA servers).
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Literal, Sequence

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True)
class GenerationParams:
    max_tokens: int
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None


@dataclass(frozen=True)
class PreparedPrompt:
    """Backend-specific encoded prompt. ``prompt_tokens`` is reported to clients."""
    token_ids: tuple[int, ...]
    prompt_tokens: int


@dataclass(frozen=True)
class TokenOutput:
    token_id: int
    text: str  # may be "" when a multi-byte character spans tokens


@dataclass
class GenerationOutcome:
    finish_reason: str | None = None  # "stop" | "length" | "cancelled"
    completion_tokens: int = 0


@dataclass(frozen=True)
class BackendModelInfo:
    model_id: str
    version: str
    architecture: str
    parameter_count: int
    context_length: int
    checkpoint_bytes: int
    extra: dict = field(default_factory=dict)


class BackendError(Exception):
    """Base class for errors a backend reports to the orchestration layer."""

    code = "backend_error"


class ContextLengthExceeded(BackendError):
    code = "context_length_exceeded"


class ModelLoadError(BackendError):
    code = "model_load_failed"


class InferenceBackend(ABC):
    name: str = "abstract"

    @abstractmethod
    def load(self, artifact_path: Path) -> BackendModelInfo: ...

    @abstractmethod
    def unload(self) -> None: ...

    @property
    @abstractmethod
    def info(self) -> BackendModelInfo | None: ...

    @abstractmethod
    def prepare_chat(self, messages: Sequence[Message], max_tokens: int) -> PreparedPrompt:
        """Encode a conversation; raise ContextLengthExceeded if
        prompt + max_tokens does not fit the model's context."""

    @abstractmethod
    def generate(
        self,
        prompt: PreparedPrompt,
        params: GenerationParams,
        cancel: threading.Event,
        outcome: GenerationOutcome,
    ) -> Iterator[TokenOutput]:
        """Yield tokens; set ``outcome`` before returning."""
