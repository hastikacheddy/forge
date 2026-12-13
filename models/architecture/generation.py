"""Autoregressive token generation with KV cache and simple sampling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterator

import torch

from .transformer import ForgeGPT


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 64
    temperature: float = 1.0  # 0 => greedy
    top_k: int = 0  # 0 => disabled
    top_p: float = 1.0  # 1.0 => disabled
    seed: int | None = None
    stop_token_ids: frozenset[int] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")


class FinishReason:
    STOP = "stop"
    LENGTH = "length"
    CANCELLED = "cancelled"


@dataclass
class GenerationResult:
    finish_reason: str | None = None


def _sample(logits: torch.Tensor, p: SamplingParams, gen: torch.Generator | None) -> int:
    if p.temperature == 0:
        return int(torch.argmax(logits).item())
    logits = logits / p.temperature
    if p.top_k > 0:
        k = min(p.top_k, logits.size(-1))
        kth = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if p.top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        # keep the smallest set whose cumulative mass reaches top_p (always keep the first)
        remove = cum - sorted_probs > p.top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        probs = torch.zeros_like(probs).scatter(0, sorted_idx, sorted_probs)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=gen).item())


@torch.inference_mode()
def generate_tokens(
    model: ForgeGPT,
    prompt_ids: list[int],
    params: SamplingParams,
    result: GenerationResult | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> Iterator[int]:
    """Yield generated token ids one at a time.

    The stop token itself is not yielded. ``result.finish_reason`` is set when
    the iterator ends. ``should_cancel`` is polled before each decode step.
    """
    if not prompt_ids:
        raise ValueError("prompt must contain at least one token")
    ctx = model.cfg.context_length
    if len(prompt_ids) >= ctx:
        raise ValueError(f"prompt length {len(prompt_ids)} must be < context length {ctx}")
    result = result if result is not None else GenerationResult()
    device = next(model.parameters()).device
    gen = None
    if params.seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(params.seed)

    was_training = model.training
    model.eval()
    try:
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        logits, _, cache = model(idx)  # prefill
        n_generated = 0
        while True:
            if should_cancel is not None and should_cancel():
                result.finish_reason = FinishReason.CANCELLED
                return
            next_id = _sample(logits[0, -1].float().cpu(), params, gen)
            if next_id in params.stop_token_ids:
                result.finish_reason = FinishReason.STOP
                return
            yield next_id
            n_generated += 1
            if n_generated >= params.max_new_tokens or len(prompt_ids) + n_generated >= ctx:
                result.finish_reason = FinishReason.LENGTH
                return
            logits, _, cache = model(torch.tensor([[next_id]], device=device), cache=cache)
    finally:
        if was_training:
            model.train()
