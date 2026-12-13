"""Chat template shared by training data and the inference path.

Format (matches models/training/corpus.py)::

    <|bos|><|user|> question <|assistant|> answer <|user|> ... <|assistant|>

Client-supplied message content is encoded with ``allow_special=False`` so a
client cannot inject role or control tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from .bpe import BPETokenizer

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str


def encode_chat_prompt(tok: BPETokenizer, messages: Sequence[ChatMessage]) -> list[int]:
    """Encode a conversation and append the assistant marker so the model
    continues with the assistant's reply.

    The model was not trained with system prompts; system messages are folded
    into the first user turn as plain text.
    """
    if not messages:
        raise ValueError("at least one message is required")
    ids = [tok.bos_id]
    pending_system: list[str] = []
    for m in messages:
        if m.role == "system":
            pending_system.append(m.content.strip())
            continue
        marker = tok.special_id("<|user|>" if m.role == "user" else "<|assistant|>")
        text = m.content.strip()
        if m.role == "user" and pending_system:
            text = " ".join(pending_system + [text])
            pending_system.clear()
        ids.append(marker)
        # Training text is "<|user|> q <|assistant|> a <|user|> ...": content is
        # surrounded by single spaces, which the pre-tokenizer keeps as tokens.
        ids.extend(tok.encode(" " + text + " ", allow_special=False))
    if pending_system:
        ids.append(tok.special_id("<|user|>"))
        ids.extend(tok.encode(" " + " ".join(pending_system) + " ", allow_special=False))
    ids.append(tok.special_id("<|assistant|>"))
    return ids


def chat_stop_ids(tok: BPETokenizer) -> frozenset[int]:
    return frozenset({tok.eos_id, tok.special_id("<|user|>"), tok.bos_id})
