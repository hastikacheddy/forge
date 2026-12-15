"""Train the FORGE workload model from a YAML config.

    python -m models.training.train --config configs/train/forge-tiny.yaml

Steps: generate corpus (seeded) -> train BPE tokenizer -> encode -> train
Transformer -> write artifact (weights / tokenizer / config / metadata) ->
write loss log, loss curve and size report.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from models.architecture.transformer import ForgeGPT, ModelConfig
from models.registry.artifact import artifact_dir, save_artifact
from models.tokenizer.bpe import BPETokenizer
from models.training.corpus import write_corpus


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def lr_at(step: int, t: dict[str, Any]) -> float:
    if step < t["warmup_steps"]:
        return t["learning_rate"] * (step + 1) / t["warmup_steps"]
    progress = (step - t["warmup_steps"]) / max(1, t["max_steps"] - t["warmup_steps"])
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return t["min_learning_rate"] + (t["learning_rate"] - t["min_learning_rate"]) * cos


def get_batch(data: torch.Tensor, ctx: int, bs: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(0, len(data) - ctx - 1, (bs,), generator=gen)
    x = torch.stack([data[i:i + ctx] for i in ix.tolist()])
    y = torch.stack([data[i + 1:i + 1 + ctx] for i in ix.tolist()])
    return x, y


@torch.no_grad()
def evaluate(model: ForgeGPT, data: torch.Tensor, ctx: int, bs: int, n: int, seed: int) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(seed)  # same val batches at every eval
    losses = []
    for _ in range(n):
        x, y = get_batch(data, ctx, bs, gen)
        _, loss, _ = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def configure_optimizer(model: ForgeGPT, lr: float, wd: float) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95),
    )


def plot_losses(log: list[dict[str, Any]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr = [(r["step"], r["train_loss"]) for r in log if "train_loss" in r]
    va = [(r["step"], r["val_loss"]) for r in log if "val_loss" in r]
    fig, ax = plt.subplots(figsize=(7, 4))
    if tr:
        ax.plot(*zip(*tr), label="train (smoothed over log interval)", linewidth=1.5)
    if va:
        ax.plot(*zip(*va), label="validation", linewidth=1.5, marker="o", markersize=3)
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy loss (nats/token)")
    ax.set_title("FORGE workload model — training loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(cfg: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    t_cfg = cfg["training"]
    set_seed(cfg["seed"])
    torch.set_num_threads(int(t_cfg["threads"]))
    device = t_cfg["device"]

    # 1. corpus
    c = cfg["corpus"]
    t0 = time.perf_counter()
    manifest = write_corpus(repo_root / c["out_dir"], c["seed"], c["docs"], c["chat_fraction"])
    text = (repo_root / c["out_dir"] / "corpus.txt").read_text(encoding="utf-8")
    print(f"corpus: {manifest.n_chars:,} chars sha256={manifest.sha256[:12]} ({time.perf_counter() - t0:.1f}s)")

    # 2. tokenizer
    t0 = time.perf_counter()
    tok = BPETokenizer.train(text, cfg["tokenizer"]["vocab_size"])
    tok_time = time.perf_counter() - t0
    ids = np.array(tok.encode(text), dtype=np.int64)
    print(f"tokenizer: vocab={tok.vocab_size} merges={len(tok.merges)} tokens={len(ids):,} "
          f"chars/token={len(text) / len(ids):.2f} ({tok_time:.1f}s train)")

    split = int(len(ids) * (1 - t_cfg["val_fraction"]))
    train_data = torch.from_numpy(ids[:split])
    val_data = torch.from_numpy(ids[split:])

    # 3. model
    m = cfg["model"]
    mcfg = ModelConfig(vocab_size=tok.vocab_size, **m)
    model = ForgeGPT(mcfg).to(device)
    n_params = model.num_parameters()
    print(f"model: {n_params:,} parameters (~{n_params * 4 / 1e6:.1f} MB fp32)")

    opt = configure_optimizer(model, t_cfg["learning_rate"], t_cfg["weight_decay"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    ctx, bs = mcfg.context_length, t_cfg["batch_size"]
    log: list[dict[str, Any]] = []
    running: list[float] = []
    model.train()
    t_train = time.perf_counter()
    for step in range(t_cfg["max_steps"]):
        lr = lr_at(step, t_cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(train_data, ctx, bs, gen)
        x, y = x.to(device), y.to(device)
        _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"])
        opt.step()
        running.append(loss.item())
        last = step == t_cfg["max_steps"] - 1
        if (step + 1) % t_cfg["log_interval"] == 0 or last:
            rec = {"step": step + 1, "train_loss": float(np.mean(running)), "lr": lr,
                   "elapsed_s": round(time.perf_counter() - t_train, 2)}
            running.clear()
            log.append(rec)
            print(f"step {rec['step']:5d} loss {rec['train_loss']:.4f} lr {lr:.2e} t={rec['elapsed_s']}s")
        if (step + 1) % t_cfg["eval_interval"] == 0 or last:
            vl = evaluate(model, val_data, ctx, bs, t_cfg["eval_batches"], cfg["seed"])
            log.append({"step": step + 1, "val_loss": vl})
            print(f"step {step + 1:5d} val_loss {vl:.4f}")
    train_seconds = time.perf_counter() - t_train

    # 4. artifact
    final_val = next(r["val_loss"] for r in reversed(log) if "val_loss" in r)
    training_meta = {
        "config": cfg,
        "corpus_manifest": json.loads(manifest.to_json()),
        "tokenizer_train_seconds": round(tok_time, 2),
        "train_tokens": int(len(train_data)),
        "val_tokens": int(len(val_data)),
        "tokens_seen": int(t_cfg["max_steps"] * bs * ctx),
        "train_seconds": round(train_seconds, 1),
        "final_val_loss": round(final_val, 4),
        "final_val_perplexity": round(math.exp(final_val), 3),
        "device": device,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    out = save_artifact(repo_root / cfg["output"]["checkpoint_root"], cfg["model_id"], cfg["version"],
                        model.cpu(), tok, training_meta)

    report_dir = repo_root / cfg["output"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{cfg['model_id']}-{cfg['version']}"
    (report_dir / f"{stem}-loss.jsonl").write_text("\n".join(json.dumps(r) for r in log) + "\n", encoding="utf-8")
    plot_losses(log, report_dir / f"{stem}-loss.png")
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    print(f"saved artifact to {out}")
    return meta


def refuse_existing_version(cfg: dict[str, Any], repo_root: Path) -> None:
    """Versions never change once written, so stop before training for an hour, not after."""
    d = artifact_dir(repo_root / cfg["output"]["checkpoint_root"], cfg["model_id"], cfg["version"])
    if d.exists():
        raise SystemExit(f"{cfg['model_id']} {cfg['version']} already exists; set a new version in the config")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/train/forge-tiny.yaml"))
    ap.add_argument("--max-steps", type=int, default=None, help="override for quick runs")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.max_steps is not None:
        cfg["training"]["max_steps"] = args.max_steps
    repo_root = Path(__file__).resolve().parents[2]
    refuse_existing_version(cfg, repo_root)
    meta = run(cfg, repo_root)
    print(json.dumps({k: meta[k] for k in ("parameter_count", "checkpoint_bytes")}, indent=2))


if __name__ == "__main__":
    main()
