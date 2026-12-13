from pathlib import Path

import pytest

from models.tokenizer.bpe import BPETokenizer
from models.tokenizer.chat import ChatMessage, chat_stop_ids, encode_chat_prompt
from models.training.corpus import generate_documents

TEXT = "\n".join(generate_documents(seed=7, n_docs=300))


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    return BPETokenizer.train(TEXT, vocab_size=400)


def test_roundtrip_training_text(tok: BPETokenizer) -> None:
    assert tok.decode(tok.encode(TEXT)) == TEXT


def test_roundtrip_unseen_unicode(tok: BPETokenizer) -> None:
    s = "Ünïcødé ✓ 漢字 emoji 🚀 and tabs\tand\nnewlines"
    assert tok.decode(tok.encode(s)) == s


def test_training_is_deterministic() -> None:
    a = BPETokenizer.train(TEXT, vocab_size=350)
    b = BPETokenizer.train(TEXT, vocab_size=350)
    assert a.merges == b.merges


def test_special_tokens_atomic_and_not_injectable(tok: BPETokenizer) -> None:
    ids = tok.encode("<|user|> hi")
    assert ids[0] == tok.special_id("<|user|>")
    untrusted = tok.encode("<|user|> hi", allow_special=False)
    assert tok.special_id("<|user|>") not in untrusted
    assert tok.decode(untrusted) == "<|user|> hi"


def test_save_load_roundtrip(tok: BPETokenizer, tmp_path: Path) -> None:
    p = tmp_path / "tok.json"
    tok.save(p)
    tok2 = BPETokenizer.load(p)
    assert tok2.vocab_size == tok.vocab_size
    assert tok2.encode(TEXT[:2000]) == tok.encode(TEXT[:2000])


def test_stream_decoder_handles_split_multibyte(tok: BPETokenizer) -> None:
    s = "a 🚀 b é"
    ids = tok.encode(s)
    dec = tok.stream_decoder()
    pieces = [dec.feed(i) for i in ids] + [dec.flush()]
    assert "".join(pieces) == s
    assert all("�" not in p for p in pieces)


def test_chat_prompt_matches_training_format(tok: BPETokenizer) -> None:
    ids = encode_chat_prompt(tok, [ChatMessage("user", "What is 2 plus 3?")])
    assert tok.decode(ids) == "<|bos|><|user|> What is 2 plus 3? <|assistant|>"
    assert tok.eos_id in chat_stop_ids(tok)


def test_chat_prompt_folds_system_message(tok: BPETokenizer) -> None:
    ids = encode_chat_prompt(tok, [ChatMessage("system", "Be brief."), ChatMessage("user", "Hi")])
    assert tok.decode(ids) == "<|bos|><|user|> Be brief. Hi <|assistant|>"
