"""Request/response schemas for the OpenAI-style chat completion subset that
FORGE supports. Unsupported features are rejected explicitly rather than
silently ignored; see ``UNSUPPORTED``."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ChatMessageIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant"]
    content: str
    name: str | None = None  # accepted, unused


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_usage: bool = False


# field -> value(s) that are accepted because they are equivalent to "off"
NEUTRAL_VALUES: dict[str, tuple[Any, ...]] = {
    "n": (None, 1),
    "presence_penalty": (None, 0, 0.0),
    "frequency_penalty": (None, 0, 0.0),
    "logprobs": (None, False),
    "top_logprobs": (None, 0),
    "logit_bias": (None, {}),
    "stop": (None, [], ""),
    "tools": (None, []),
    "tool_choice": (None, "none"),
    "response_format": (None, {"type": "text"}),
    "parallel_tool_calls": (None,),
    "functions": (None, []),
    "function_call": (None, "none"),
}


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1, max_length=128)
    messages: list[ChatMessageIn] = Field(min_length=1)
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    temperature: float = Field(1.0, ge=0.0, le=2.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    top_k: int = Field(0, ge=0, le=1000)  # extension
    seed: int | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    user: str | None = None  # accepted, unused

    @model_validator(mode="after")
    def _reject_unsupported(self) -> "ChatCompletionRequest":
        extras = self.model_extra or {}
        for name, value in extras.items():
            if name not in NEUTRAL_VALUES:
                raise ValueError(f"unsupported parameter: {name!r}")
            if value not in NEUTRAL_VALUES[name]:
                raise ValueError(f"unsupported value for {name!r}: this server does not implement it")
        if self.max_tokens and self.max_completion_tokens and self.max_tokens != self.max_completion_tokens:
            raise ValueError("max_tokens and max_completion_tokens disagree")
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options requires stream=true")
        return self

    @property
    def requested_max_tokens(self) -> int | None:
        return self.max_completion_tokens or self.max_tokens


_ID_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,63}$"


class LoadModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str | None = Field(None, pattern=_ID_PATTERN)
    replicas: int | None = Field(None, ge=1, le=16)
    wait: bool = False  # block until the model serves (or fails)
    timeout_s: float | None = Field(None, gt=0, le=600)


class ReplaceModelRequest(BaseModel):
    """Blue/green switch to another registered version; always waits for the outcome."""

    model_config = ConfigDict(extra="forbid")
    version: str = Field(..., pattern=_ID_PATTERN)
    replicas: int | None = Field(None, ge=1, le=16)  # default: as many as the current deployment
    timeout_s: float | None = Field(None, gt=0, le=600)


class UnloadModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    wait: bool = False
    drain: bool = True  # let in-flight requests finish before stopping workers


class SchedulerUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy: Literal["fifo", "least_loaded", "resource_aware", "priority"]


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatMessageOut(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class Choice(BaseModel):
    index: int = 0
    message: ChatMessageOut
    finish_reason: str


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage
