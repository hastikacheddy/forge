"""Milestone 1 baseline: single-process, in-memory inference performance of
the workload model, with no gateway, queue or IPC in the path.

Measures, per (torch thread count, prompt length):
  * model load time and process RSS before/after load
  * prefill latency (= time to first token without any serving overhead)
  * inter-token latency (decode step, KV cache) — mean / p50 / p95
  * decode throughput (tokens/s)

Raw per-run measurements, the configuration and machine information are
written to benchmarks/results/<UTC timestamp>-baseline/.

    python benchmarks/experiments/baseline_inference.py --threads 1 2 6 --repeats 5
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from models.architecture.generation import SamplingParams, generate_tokens  # noqa: E402
from models.registry.artifact import artifact_dir, load_artifact  # noqa: E402


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def machine_info() -> dict:
    vm = psutil.virtual_memory()
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / 1e9, 2),
        "ram_available_gb_at_start": round(vm.available / 1e9, 2),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }


def run_once(model: torch.nn.Module, prompt: list[int], n_new: int) -> dict:
    params = SamplingParams(max_new_tokens=n_new, temperature=0)  # no stop tokens: fixed length
    stamps: list[float] = []
    t0 = time.perf_counter()
    for _ in generate_tokens(model, prompt, params):
        stamps.append(time.perf_counter())
    ttft = stamps[0] - t0
    itl = [b - a for a, b in zip(stamps, stamps[1:])]
    total = stamps[-1] - t0
    return {
        "prompt_tokens": len(prompt),
        "output_tokens": len(stamps),
        "prefill_ttft_s": ttft,
        "itl_s": itl,
        "total_s": total,
        "decode_tokens_per_s": (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="forge-tiny")
    ap.add_argument("--version", default="1.0.0")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 6])
    ap.add_argument("--prompt-lengths", type=int, nargs="+", default=[16, 64, 128])
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", type=Path, default=REPO / "benchmarks" / "results")
    args = ap.parse_args()

    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    art = load_artifact(artifact_dir(REPO / "models" / "checkpoints", args.model_id, args.version))
    load_s = time.perf_counter() - t0
    rss1 = proc.memory_info().rss
    ctx = art.config.context_length
    if max(args.prompt_lengths) + args.new_tokens >= ctx:
        raise SystemExit(f"prompt + new tokens must be < context length {ctx}")

    # Deterministic prompt token ids drawn from the real corpus vocabulary.
    base = art.tokenizer.encode("Once upon a time, there was a brave fox named Pip who lived near the river. " * 20)
    runs = []
    for threads in args.threads:
        torch.set_num_threads(threads)
        for plen in args.prompt_lengths:
            prompt = base[:plen]
            for _ in range(args.warmup):
                run_once(art.model, prompt, args.new_tokens)
            for rep in range(args.repeats):
                r = run_once(art.model, prompt, args.new_tokens)
                r.update({"threads": threads, "repeat": rep})
                runs.append(r)

    summary = []
    for threads in args.threads:
        for plen in args.prompt_lengths:
            rs = [r for r in runs if r["threads"] == threads and r["prompt_tokens"] == plen]
            itl = [x for r in rs for x in r["itl_s"]]
            summary.append({
                "threads": threads,
                "prompt_tokens": plen,
                "output_tokens": args.new_tokens,
                "ttft_ms_p50": round(1000 * statistics.median(r["prefill_ttft_s"] for r in rs), 2),
                "itl_ms_mean": round(1000 * statistics.mean(itl), 2),
                "itl_ms_p50": round(1000 * pct(itl, 0.5), 2),
                "itl_ms_p95": round(1000 * pct(itl, 0.95), 2),
                "decode_tok_s_mean": round(statistics.mean(r["decode_tokens_per_s"] for r in rs), 1),
                "total_s_p50": round(statistics.median(r["total_s"] for r in rs), 3),
            })

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out / f"{stamp}-baseline"
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "experiment": "baseline_inference",
        "config": vars(args) | {"out": str(args.out.relative_to(REPO)) if args.out.is_relative_to(REPO) else "<external>"},
        "model": {k: art.metadata[k] for k in ("model_id", "version", "parameter_count", "checkpoint_bytes")},
        "machine": machine_info(),
        "load": {"load_s": round(load_s, 3), "rss_before_mb": round(rss0 / 2**20, 1),
                 "rss_after_mb": round(rss1 / 2**20, 1)},
        "summary": summary,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "raw_runs.json").write_text(json.dumps(runs), encoding="utf-8")
    print(json.dumps(result["load"], indent=2))
    hdr = f"{'thr':>3} {'prompt':>6} {'ttft_ms':>8} {'itl_p50':>8} {'itl_p95':>8} {'tok/s':>7}"
    print(hdr)
    for s in summary:
        print(f"{s['threads']:>3} {s['prompt_tokens']:>6} {s['ttft_ms_p50']:>8} {s['itl_ms_p50']:>8} "
              f"{s['itl_ms_p95']:>8} {s['decode_tok_s_mean']:>7}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
