"""Byte-level BPE tokenizer, trained locally.

* Base alphabet: the 256 byte values (ids 0..255), so every UTF-8 string is
  encodable and decoding is lossless.
* Special tokens occupy ids 256..256+len(SPECIAL_TOKENS)-1 and are matched
  verbatim in input text.
* Merges are learned greedily by pair frequency over pre-tokenized words
  (GPT-2 style), and applied at encode time by merge rank.

Serialized as a single JSON file; no third-party tokenizer library is used.
"""

from __future__ import annotations

import codecs
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

FORMAT_VERSION = 1

SPECIAL_TOKENS: tuple[str, ...] = ("<|bos|>", "<|eos|>", "<|pad|>", "<|user|>", "<|assistant|>")

# Single digits are kept as separate pieces, which helps a tiny model with arithmetic.
PRETOKENIZE_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)


@dataclass
class BPETokenizer:
    merges: list[tuple[int, int]]
    special_tokens: tuple[str, ...] = SPECIAL_TOKENS
    pattern: str = PRETOKENIZE_PATTERN
    _ranks: dict[tuple[int, int], int] = field(init=False, repr=False)
    _vocab: dict[int, bytes] = field(init=False, repr=False)
    _special_to_id: dict[str, int] = field(init=False, repr=False)
    _special_re: re.Pattern[str] = field(init=False, repr=False)
    _word_re: re.Pattern[str] = field(init=False, repr=False)
    _cache: dict[str, tuple[int, ...]] = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        self._special_to_id = {tok: 256 + i for i, tok in enumerate(self.special_tokens)}
        first_merge_id = 256 + len(self.special_tokens)
        self._ranks = {pair: i for i, pair in enumerate(self.merges)}
        self._vocab = {i: bytes([i]) for i in range(256)}
        for tok, idx in self._special_to_id.items():
            self._vocab[idx] = tok.encode("utf-8")
        for i, (a, b) in enumerate(self.merges):
            self._vocab[first_merge_id + i] = self._vocab[a] + self._vocab[b]
        self._special_re = re.compile("(" + "|".join(re.escape(t) for t in self.special_tokens) + ")")
        self._word_re = re.compile(self.pattern)
        self._first_merge_id = first_merge_id

    # ------------------------------------------------------------------ properties
    @property
    def vocab_size(self) -> int:
        return self._first_merge_id + len(self.merges)

    def special_id(self, token: str) -> int:
        return self._special_to_id[token]

    @property
    def bos_id(self) -> int:
        return self._special_to_id["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self._special_to_id["<|eos|>"]

    @property
    def pad_id(self) -> int:
        return self._special_to_id["<|pad|>"]

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, text: str, vocab_size: int, pattern: str = PRETOKENIZE_PATTERN,
              special_tokens: tuple[str, ...] = SPECIAL_TOKENS) -> "BPETokenizer":
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError(f"vocab_size must be >= {256 + len(special_tokens)}")
        special_re = re.compile("|".join(re.escape(t) for t in special_tokens))
        word_re = re.compile(pattern)

        word_counts: Counter[str] = Counter()
        for chunk in special_re.split(text):
            word_counts.update(word_re.findall(chunk))

        words: list[list[int]] = [list(w.encode("utf-8")) for w in word_counts]
        counts: list[int] = list(word_counts.values())
        merges: list[tuple[int, int]] = []
        next_id = 256 + len(special_tokens)

        for _ in range(n_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for w, c in zip(words, counts):
                for i in range(len(w) - 1):
                    pair_counts[(w[i], w[i + 1])] += c
            if not pair_counts:
                break  # corpus fully merged; vocabulary ends up smaller than requested
            # Deterministic tie-break: highest count, then smallest pair.
            best = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            merges.append(best)
            for w in words:
                i = 0
                while i < len(w) - 1:
                    if w[i] == best[0] and w[i + 1] == best[1]:
                        w[i:i + 2] = [next_id]
                    i += 1
            next_id += 1
        return cls(merges=merges, special_tokens=special_tokens, pattern=pattern)

    # ------------------------------------------------------------------ encode / decode
    def _bpe_word(self, word: str) -> tuple[int, ...]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        ids = list(word.encode("utf-8"))
        while len(ids) > 1:
            best_rank, best_i = None, -1
            for i in range(len(ids) - 1):
                r = self._ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_rank is None:
                break
            ids[best_i:best_i + 2] = [self._first_merge_id + best_rank]
        out = tuple(ids)
        if len(self._cache) < 100_000:
            self._cache[word] = out
        return out

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Encode text. With ``allow_special=False`` special-token strings are
        treated as ordinary text (used for untrusted client content)."""
        out: list[int] = []
        chunks: Iterable[str] = self._special_re.split(text) if allow_special else [text]
        for chunk in chunks:
            if not chunk:
                continue
            if allow_special and chunk in self._special_to_id:
                out.append(self._special_to_id[chunk])
                continue
            for word in self._word_re.findall(chunk):
                out.extend(self._bpe_word(word))
        return out

    def token_bytes(self, token_id: int) -> bytes:
        return self._vocab[token_id]

    def decode(self, ids: Iterable[int], skip_special: bool = False) -> str:
        special_ids = set(self._special_to_id.values())
        data = b"".join(self._vocab[i] for i in ids if not (skip_special and i in special_ids))
        return data.decode("utf-8", errors="replace")

    def stream_decoder(self, skip_special: bool = True) -> "StreamDecoder":
        return StreamDecoder(self, skip_special)

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {
            "format_version": FORMAT_VERSION,
            "type": "byte_level_bpe",
            "pattern": self.pattern,
            "special_tokens": list(self.special_tokens),
            "merges": [list(m) for m in self.merges],
            "vocab_size": self.vocab_size,
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("format_version") != FORMAT_VERSION or d.get("type") != "byte_level_bpe":
            raise ValueError(f"unsupported tokenizer file: {path}")
        tok = cls(merges=[tuple(m) for m in d["merges"]],  # type: ignore[misc]
                  special_tokens=tuple(d["special_tokens"]), pattern=d["pattern"])
        if tok.vocab_size != d["vocab_size"]:
            raise ValueError("tokenizer vocab_size mismatch")
        return tok


class StreamDecoder:
    """Incremental decoder: feed token ids one at a time, get text pieces that
    are always valid UTF-8 (multi-byte characters split across tokens are held
    back until complete)."""

    def __init__(self, tokenizer: BPETokenizer, skip_special: bool = True) -> None:
        self._tok = tokenizer
        self._skip = set(tokenizer._special_to_id.values()) if skip_special else set()
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, token_id: int) -> str:
        if token_id in self._skip:
            return ""
        return self._dec.decode(self._tok.token_bytes(token_id))

    def flush(self) -> str:
        return self._dec.decode(b"", final=True)
