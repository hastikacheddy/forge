import hashlib
from pathlib import Path

from models.training.corpus import ASSISTANT, BOS, EOS, USER, generate_documents, write_corpus


def test_corpus_is_reproducible(tmp_path: Path) -> None:
    a = write_corpus(tmp_path / "a", seed=11, n_docs=200)
    b = write_corpus(tmp_path / "b", seed=11, n_docs=200)
    assert a.sha256 == b.sha256
    assert a.sha256 == hashlib.sha256((tmp_path / "a" / "corpus.txt").read_bytes()).hexdigest()


def test_corpus_changes_with_seed() -> None:
    assert generate_documents(1, 50) != generate_documents(2, 50)


def test_documents_are_framed_and_contain_chat() -> None:
    docs = generate_documents(3, 500, chat_fraction=0.5)
    assert all(d.startswith(BOS) and d.endswith(EOS) for d in docs)
    chats = [d for d in docs if USER in d]
    assert chats and all(ASSISTANT in d for d in chats)
