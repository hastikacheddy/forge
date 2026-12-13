"""Inference smoke test: load a saved artifact from disk (checksums verified)
and run a few chat prompts end to end.

    python scripts/smoke_test.py [--model-id forge-tiny --version 1.0.0]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from models.architecture.generation import GenerationResult, SamplingParams, generate_tokens  # noqa: E402
from models.registry.artifact import artifact_dir, load_artifact  # noqa: E402
from models.tokenizer.chat import ChatMessage, chat_stop_ids, encode_chat_prompt  # noqa: E402

PROMPTS = [
    "What color is the sky?",
    "What is 3 plus 4?",
    "What is the opposite of hot?",
    "Tell me a short story about a fox.",
    "Hello!",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="forge-tiny")
    ap.add_argument("--version", default="1.0.0")
    ap.add_argument("--root", type=Path, default=REPO / "models" / "checkpoints")
    args = ap.parse_args()

    t0 = time.perf_counter()
    art = load_artifact(artifact_dir(args.root, args.model_id, args.version))
    print(f"loaded {args.model_id}@{args.version}: {art.metadata['parameter_count']:,} params "
          f"in {time.perf_counter() - t0:.2f}s (checksums verified)")
    stops = chat_stop_ids(art.tokenizer)
    failures = 0
    for prompt in PROMPTS:
        ids = encode_chat_prompt(art.tokenizer, [ChatMessage("user", prompt)])
        res = GenerationResult()
        params = SamplingParams(max_new_tokens=48, temperature=0, stop_token_ids=stops)
        out = list(generate_tokens(art.model, ids, params, res))
        text = art.tokenizer.decode(out, skip_special=True).strip()
        ok = bool(text) and res.finish_reason in ("stop", "length")
        failures += not ok
        print(f"[{'ok' if ok else 'FAIL'}] {prompt!r} -> {text!r} (finish={res.finish_reason}, tokens={len(out)})")
    print("SMOKE TEST", "PASSED" if failures == 0 else f"FAILED ({failures})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
