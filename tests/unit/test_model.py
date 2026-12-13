import json
from pathlib import Path

import pytest
import torch

from models.architecture.generation import FinishReason, GenerationResult, SamplingParams, generate_tokens
from models.architecture.transformer import ForgeGPT, ModelConfig
from models.registry.artifact import ArtifactError, artifact_dir, load_artifact, save_artifact
from models.tokenizer.bpe import BPETokenizer
from models.training.corpus import generate_documents

SMALL = ModelConfig(vocab_size=300, context_length=32, d_model=32, n_layers=2, n_heads=2, d_ff=64, dropout=0.0)


@pytest.fixture()
def model() -> ForgeGPT:
    torch.manual_seed(0)
    return ForgeGPT(SMALL).eval()


def test_reference_config_parameter_count() -> None:
    cfg = ModelConfig(vocab_size=916, context_length=256, d_model=256, n_layers=4, n_heads=4, d_ff=1024)
    n = ForgeGPT(cfg).num_parameters()
    assert 2_000_000 <= n <= 5_000_000


def test_forward_shapes_and_loss(model: ForgeGPT) -> None:
    x = torch.randint(0, SMALL.vocab_size, (3, 16))
    logits, loss, cache = model(x, x)
    assert logits.shape == (3, 16, SMALL.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    assert len(cache) == SMALL.n_layers


def test_kv_cache_matches_full_forward(model: ForgeGPT) -> None:
    x = torch.randint(0, SMALL.vocab_size, (1, 20))
    full, _, _ = model(x)
    _, _, cache = model(x[:, :12])
    out = []
    for t in range(12, 20):
        step, _, cache = model(x[:, t:t + 1], cache=cache)
        out.append(step)
    inc = torch.cat(out, dim=1)
    torch.testing.assert_close(inc, full[:, 12:], atol=1e-5, rtol=1e-4)


def test_context_overflow_rejected(model: ForgeGPT) -> None:
    with pytest.raises(ValueError):
        model(torch.zeros(1, SMALL.context_length + 1, dtype=torch.long))


def test_greedy_generation_deterministic(model: ForgeGPT) -> None:
    p = SamplingParams(max_new_tokens=8, temperature=0)
    a = list(generate_tokens(model, [1, 2, 3], p))
    b = list(generate_tokens(model, [1, 2, 3], p))
    assert a == b and len(a) == 8


def test_seeded_sampling_deterministic(model: ForgeGPT) -> None:
    p = SamplingParams(max_new_tokens=10, temperature=1.0, top_k=20, top_p=0.9, seed=42)
    assert list(generate_tokens(model, [5], p)) == list(generate_tokens(model, [5], p))


def test_generation_stops_at_context_limit(model: ForgeGPT) -> None:
    res = GenerationResult()
    out = list(generate_tokens(model, list(range(1, 29)), SamplingParams(max_new_tokens=100, temperature=0), res))
    assert len(out) == SMALL.context_length - 28
    assert res.finish_reason == FinishReason.LENGTH


def test_generation_stop_token(model: ForgeGPT) -> None:
    first = next(generate_tokens(model, [1, 2], SamplingParams(max_new_tokens=5, temperature=0)))
    res = GenerationResult()
    out = list(generate_tokens(model, [1, 2], SamplingParams(max_new_tokens=5, temperature=0,
                                                             stop_token_ids=frozenset({first})), res))
    assert out == [] and res.finish_reason == FinishReason.STOP


def test_generation_cancellation(model: ForgeGPT) -> None:
    calls = {"n": 0}

    def cancel() -> bool:
        calls["n"] += 1
        return calls["n"] > 3

    res = GenerationResult()
    out = list(generate_tokens(model, [1], SamplingParams(max_new_tokens=50, temperature=0), res, cancel))
    assert len(out) == 3 and res.finish_reason == FinishReason.CANCELLED


def _make_artifact(tmp_path: Path) -> Path:
    tok = BPETokenizer.train("\n".join(generate_documents(1, 50)), vocab_size=300)
    cfg = ModelConfig(vocab_size=tok.vocab_size, context_length=32, d_model=32, n_layers=1, n_heads=2, d_ff=64)
    return save_artifact(tmp_path, "unit-model", "0.0.1", ForgeGPT(cfg), tok, {"note": "test"})


def test_artifact_roundtrip(tmp_path: Path) -> None:
    d = _make_artifact(tmp_path)
    for f in ("model.pt", "tokenizer.json", "config.json", "metadata.json"):
        assert (d / f).is_file()
    art = load_artifact(d)
    assert art.metadata["parameter_count"] == art.model.num_parameters()
    assert not art.model.training


def test_artifact_checksum_mismatch_detected(tmp_path: Path) -> None:
    d = _make_artifact(tmp_path)
    with (d / "model.pt").open("ab") as f:
        f.write(b"corruption")
    with pytest.raises(ArtifactError, match="checksum"):
        load_artifact(d)


def test_artifact_corrupt_weights_reported_as_artifact_error(tmp_path: Path) -> None:
    d = _make_artifact(tmp_path)
    (d / "model.pt").write_bytes(b"not a checkpoint")
    meta = json.loads((d / "metadata.json").read_text())
    with pytest.raises(ArtifactError):
        load_artifact(d, verify=False)
    assert meta["model_id"] == "unit-model"


@pytest.mark.parametrize("bad", ["../etc", "UPPER", "", "a/b", "a\\b", ".."])
def test_artifact_identifiers_reject_paths(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ArtifactError):
        artifact_dir(tmp_path, bad, "1.0.0")
