"""Deterministic workloads.

A workload is a seeded sequence of requests plus, for open-loop load, seeded
arrival times. The same seed always gives the same requests in the same
order, so every arm of a comparison receives identical work.

With ``ignore_stop_tokens`` set on the backend, ``max_tokens`` is the exact
output length, so the work per request does not depend on what the model says.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Iterator

SHORT_PROMPTS = (
    "What color is the sky?", "What is 3 plus 4?", "What is the opposite of hot?",
    "Tell me a short story about a fox.", "Tell me a short story about a cat.", "Hello!", "What is 12 plus 7?",
)
LONG_PROMPT = " ".join(["Tell me a short story about a fox."] * 12)

# (max_tokens, weight): mostly short answers with a tail of long ones; mean 51.2 tokens.
DEFAULT_MIX = ((16, 0.4), (48, 0.4), (128, 0.2))


@dataclass(frozen=True)
class RequestSpec:
    index: int
    prompt: str
    max_tokens: int
    headers: dict[str, str] = field(default_factory=dict)


def requests(seed: int, mix: tuple[tuple[int, float], ...] = DEFAULT_MIX,
             prompts: tuple[str, ...] = SHORT_PROMPTS) -> Iterator[RequestSpec]:
    rng = random.Random(seed)
    sizes, weights = zip(*mix)
    i = 0
    while True:
        yield RequestSpec(i, rng.choice(prompts), rng.choices(sizes, weights)[0])
        i += 1


def poisson_arrivals(seed: int, rate: float, duration_s: float) -> list[float]:
    """Arrival offsets in seconds for a Poisson process with ``rate`` requests per second."""
    if rate <= 0:
        raise ValueError("rate must be positive")
    rng = random.Random(seed)
    out: list[float] = []
    t = rng.expovariate(rate)
    while t < duration_s:
        out.append(t)
        t += rng.expovariate(rate)
    return out
