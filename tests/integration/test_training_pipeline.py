"""End-to-end: corpus -> tokenizer -> training -> artifact -> reload -> generate,
on a miniature configuration so it runs in seconds."""

from pathlib import Path

from models.architecture.generation import SamplingParams, generate_tokens
from models.registry.artifact import artifact_dir, load_artifact
from models.tokenizer.chat import ChatMessage, chat_stop_ids, encode_chat_prompt
from models.training.train import run

TINY = {
    "model_id": "pipeline-test",
    "version": "0.0.1",
    "seed": 5,
    "corpus": {"out_dir": "data/corpus", "seed": 5, "docs": 400, "chat_fraction": 0.5},
    "tokenizer": {"vocab_size": 600},
    "model": {"context_length": 64, "d_model": 32, "n_layers": 2, "n_heads": 2, "d_ff": 64,
              "dropout": 0.0, "tie_embeddings": True},
    "training": {"device": "cpu", "threads": 1, "batch_size": 8, "max_steps": 60, "learning_rate": 3e-3,
                 "min_learning_rate": 3e-4, "warmup_steps": 5, "weight_decay": 0.0, "grad_clip": 1.0,
                 "val_fraction": 0.1, "eval_interval": 30, "eval_batches": 4, "log_interval": 10},
    "output": {"checkpoint_root": "ckpt", "report_dir": "report"},
}


def test_train_save_reload_generate(tmp_path: Path) -> None:
    meta = run(TINY, tmp_path)
    assert meta["training"]["final_val_loss"] < 5.0  # well below ln(vocab) ≈ 6.4 at init
    assert (tmp_path / "report" / "pipeline-test-0.0.1-loss.png").is_file()

    art = load_artifact(artifact_dir(tmp_path / "ckpt", "pipeline-test", "0.0.1"))
    ids = encode_chat_prompt(art.tokenizer, [ChatMessage("user", "What color is the sky?")])
    out = list(generate_tokens(art.model, ids, SamplingParams(max_new_tokens=10, temperature=0,
                                                              stop_token_ids=chat_stop_ids(art.tokenizer))))
    assert len(out) <= 10
