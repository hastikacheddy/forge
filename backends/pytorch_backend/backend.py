"""Backend for the in-repo PyTorch Transformer (``models/``)."""

from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Iterator, Sequence

import torch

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
from models.architecture.generation import GenerationResult, SamplingParams, generate_tokens
from models.registry.artifact import ArtifactError, LoadedArtifact, load_artifact
from models.tokenizer.chat import ChatMessage, chat_stop_ids, encode_chat_prompt


class PyTorchBackend(InferenceBackend):
    name = "pytorch"

    def __init__(self, device: str = "cpu", torch_threads: int | None = None,
                 ignore_stop_tokens: bool = False) -> None:
        # Benchmarks only: always generate max_tokens, so each request is a fixed amount of work.
        self._ignore_stop = ignore_stop_tokens
        self._device = device
        self._threads = torch_threads
        self._art: LoadedArtifact | None = None
        self._info: BackendModelInfo | None = None

    def load(self, artifact_path: Path) -> BackendModelInfo:
        if self._threads:
            torch.set_num_threads(self._threads)
        try:
            art = load_artifact(artifact_path, device=self._device)
        except ArtifactError as e:
            raise ModelLoadError(str(e)) from e
        m = art.metadata
        self._art = art
        self._info = BackendModelInfo(
            model_id=m["model_id"], version=m["version"], architecture=m["architecture"],
            parameter_count=m["parameter_count"], context_length=art.config.context_length,
            checkpoint_bytes=m["checkpoint_bytes"], extra={"device": self._device, "backend": self.name},
        )
        return self._info

    def unload(self) -> None:
        self._art = None
        self._info = None
        gc.collect()

    @property
    def info(self) -> BackendModelInfo | None:
        return self._info

    def _require(self) -> LoadedArtifact:
        if self._art is None:
            raise ModelLoadError("no model loaded")
        return self._art

    def prepare_chat(self, messages: Sequence[Message], max_tokens: int) -> PreparedPrompt:
        art = self._require()
        ids = encode_chat_prompt(art.tokenizer, [ChatMessage(m.role, m.content) for m in messages])
        ctx = art.config.context_length
        if len(ids) + max_tokens > ctx:
            raise ContextLengthExceeded(
                f"prompt is {len(ids)} tokens and max_tokens is {max_tokens}; "
                f"together they exceed the model context of {ctx} tokens"
            )
        return PreparedPrompt(token_ids=tuple(ids), prompt_tokens=len(ids))

    def generate(
        self,
        prompt: PreparedPrompt,
        params: GenerationParams,
        cancel: threading.Event,
        outcome: GenerationOutcome,
    ) -> Iterator[TokenOutput]:
        art = self._require()
        sp = SamplingParams(
            max_new_tokens=params.max_tokens, temperature=params.temperature, top_k=params.top_k,
            top_p=params.top_p, seed=params.seed,
            stop_token_ids=frozenset() if self._ignore_stop else chat_stop_ids(art.tokenizer),
        )
        res = GenerationResult()
        dec = art.tokenizer.stream_decoder(skip_special=True)
        n = 0
        for tid in generate_tokens(art.model, list(prompt.token_ids), sp, res, cancel.is_set):
            n += 1
            yield TokenOutput(token_id=tid, text=dec.feed(tid))
        tail = dec.flush()
        if tail:
            yield TokenOutput(token_id=-1, text=tail)
        outcome.finish_reason = res.finish_reason
        outcome.completion_tokens = n
