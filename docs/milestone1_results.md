# Milestone 1 results — model & inference baseline

All figures below were measured on the reference machine (i7-10750H, 16 GB RAM,
Windows 11, PyTorch 2.15 CPU) with a browser and other desktop apps running.

## Model

| | |
|---|---|
| Parameters | 3,459,584 |
| `model.pt` (FP32 state dict) | 13.85 MB |
| Vocabulary | 916 (BPE saturated below the 1,024 cap) |
| Training | 1,200 steps × 32 × 256 tokens, 48.2 min on 6 CPU threads |
| Final validation loss | 0.424 nats/token (perplexity 1.53) on held-out text from the same template generator |

Details, loss curve and artifact checksums: [`model/forge-tiny-1.0.0.md`](model/forge-tiny-1.0.0.md).

## Smoke test (greedy decoding, `scripts/smoke_test.py`)

| Prompt | Output |
|---|---|
| What color is the sky? | The color of the sky is blue. |
| What is 3 plus 4? | 3 plus 4 is 7. |
| What is the opposite of hot? | The opposite of hot is cold. |
| Tell me a short story about a fox. | Mila the fox lived near the river. Every day Mila looked for a silver key. Mila was tired. |
| Hello! | Hello! I am a tiny model, but I will try to help. |

These prompts follow the training templates; this shows the model learned
the templates, not that it generalises.

## Baseline inference (`benchmarks/experiments/baseline_inference.py`)

Single process, model in memory, no gateway. Greedy decoding with KV cache,
64 output tokens, 5 measured runs after 2 warm-up runs per cell. Raw data:
`benchmarks/results/20261213T200003Z-baseline/`.

Model load: 0.12 s; process RSS 199 MB → 228 MB (+30 MB) on load.

| torch threads | prompt tokens | prefill / TTFT p50 (ms) | inter-token p50 (ms) | inter-token p95 (ms) | decode tok/s |
|---|---|---|---|---|---|
| 1 | 16 | 3.32 | 1.80 | 1.94 | 552 |
| 1 | 64 | 7.18 | 1.87 | 1.99 | 532 |
| 1 | 128 | 13.76 | 2.14 | 2.78 | 453 |
| 2 | 16 | 2.68 | 1.62 | 1.71 | 615 |
| 2 | 64 | 4.58 | 1.68 | 1.84 | 590 |
| 2 | 128 | 7.71 | 1.82 | 2.09 | 537 |
| 6 | 16 | 2.85 | 1.81 | 2.20 | 535 |
| 6 | 64 | 3.50 | 1.83 | 2.18 | 535 |
| 6 | 128 | 6.46 | 2.01 | 2.51 | 479 |

Observations:

* Decode is dominated by per-step overhead (Python and op dispatch), not
  FLOPs: more than 2 threads does not speed up decoding, and 6 threads is
  slower than 2. Threads help prefill on longer prompts.
* Implication for later milestones: several worker processes with 1–2 threads
  each should use this CPU better than one worker with 6 threads. Experiment 2
  later confirmed this ([findings](benchmark_report.md)).

## Live gateway check (Milestone 2 plumbing with this model)

Readiness, `/v1/models`, non-streaming and streaming completions, request and
correlation IDs, JSON logs and metrics all worked against `forge-tiny`.
Server-side end-to-end duration was 53 ms (7 tokens) and 74 ms (23 tokens,
streamed). The client measured ~370 ms to first token for the streamed
request, which points to client-side connection setup rather than server time.
Milestone 7 confirmed this: creating an `httpx` client costs about 0.3 s per
request ([findings](benchmark_report.md)).
