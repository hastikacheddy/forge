# FORGE — Hardware Compatibility Report & Implementation Plan

Status: pre-implementation (written before any substantial code).
Date of inspection: 2026-12-13.

---

## 1. Hardware & software inspection (measured on this machine)

| Item | Observed value | Implication |
|---|---|---|
| OS | Windows 11 Home Single Language (10.0.26200) | Primary target. `multiprocessing` uses `spawn`; no `fork`. |
| CPU | Intel Core i7-10750H, 6 cores / 12 threads, 2.6 GHz base | Adequate for training a ~4M-param model and for CPU inference. |
| RAM | 15.8 GB total, **~1.9 GB free at inspection time** (Chrome ≈ 6 GB resident) | **Main constraint.** Each PyTorch worker process costs ~250–400 MB RSS. Default worker count must be small (2), and admission control thresholds must be real. |
| dGPU | NVIDIA GeForce GTX 1650 Ti Max-Q, 4 GB VRAM, driver 462.21 | Optional accelerator. Driver 462 is too old for CUDA 12.x wheels; CUDA 11.8 wheels *may* work. CPU is the reference path; GPU is opportunistic. |
| iGPU | Intel UHD Graphics | Not used. |
| Disk | C: ~381 GB free | No constraint. |
| Python | **Not installed** (only the Microsoft Store alias stub) | **Blocker** — must be installed before any code runs. |
| git | **Not installed** | Needed for version control / public repo release. |
| Docker | **Not installed** | Prometheus/Grafana must run as native Windows binaries or be deferred; no Docker files are provided, because they could not be tested. |
| nvidia-smi | Present | Used by the resource manager for GPU telemetry when available. |
| winget | v1.30 present | Install path for Python and git. |

The working directory lives under **OneDrive** (`Desktop\LLM`). A Python virtual
environment must **not** be created inside the synced folder (tens of thousands
of files, file locking during sync). Plan: venv at `%USERPROFILE%\.venvs\forge`.

## 2. Proposed model configuration

Decoder-only, pre-LayerNorm GPT-style Transformer, learned positional embeddings,
tied input/output embeddings, GELU MLP, causal self-attention via
`torch.nn.functional.scaled_dot_product_attention`.

| Hyper-parameter | Value |
|---|---|
| vocab_size | 2,048 (byte-level BPE, trained locally) |
| context_length | 256 |
| d_model | 256 |
| n_layers | 4 |
| n_heads | 4 (head dim 64) |
| d_ff | 1,024 |
| dropout | 0.1 (train), 0 (inference) |

Expected parameter count (tied embeddings):

* Token embeddings: 2,048 × 256 = 524,288
* Position embeddings: 256 × 256 = 65,536
* Per block ≈ 12·d² + biases/LN ≈ 789,760 → ×4 = 3,159,040
* Final LayerNorm: 512
* **Total ≈ 3.75 M parameters → ≈ 15 MB FP32 state dict** (inside the 8–25 MB target).

The exact number will be measured from the instantiated model and reported in
the model card, not taken from this estimate.

### Tokenizer
A small byte-level BPE implemented in this repo (pure Python, ~200 lines),
trained on the corpus, serialised as JSON (`merges`, `vocab`, special tokens
`<|bos|>`, `<|eos|>`, `<|pad|>`, plus chat-role markers `<|user|>`, `<|assistant|>`).
Byte-level fallback means any input string is encodable — important for an API
that accepts arbitrary text.

### Corpus
A **reproducibly generated synthetic corpus**: a seeded procedural generator
producing short English narratives and simple dialogue turns from templates and
word lists written in this repo. No download, no licensing ambiguity, bit-for-bit
reproducible from `(generator version, seed, size)`. Target ≈ 5–8 MB of text.
Limitation (to be documented): low lexical diversity; the model will learn
template structure, not general language.

### Training budget
~4M params × 8k tokens/step ⇒ roughly 0.2 TFLOP per step. On this CPU expect
~1–2 s/step; a 2–3k-step run ≈ 45–90 min. If the CUDA 11.8 build works on the
GTX 1650 Ti, the run drops to a few minutes. The training config (seed, steps,
LR schedule, data hash) is saved alongside the checkpoint.

## 3. Architecture

```
            ┌────────────────────────── Gateway process (FastAPI + uvicorn) ──────────────────────────┐
 client ──► │ auth · rate limit · request-id · validation · SSE                                        │
            │        │                                                                                 │
            │        ▼                                                                                 │
            │  Control plane (asyncio, single event loop)                                              │
            │   ├─ ModelRouter      model_id/version → ModelSpec      (model selection)                │
            │   ├─ AdmissionControl ResourceManager snapshot vs thresholds                             │
            │   ├─ Scheduler        bounded priority queue + pluggable policy → worker (worker select.) │
            │   ├─ WorkerSupervisor spawn · ready · heartbeat · restart w/ backoff · drain · circuit br.│
            │   ├─ ModelRegistry    SQLite (models, versions, checksums, lifecycle)                    │
            │   └─ Metrics/logging  prometheus_client · JSON logs (request_id, worker_id)              │
            └───────────────┬───────────────────────────────┬─────────────────────────────────────────┘
                            │ localhost TCP, length-prefixed JSON frames
                ┌───────────▼──────────┐        ┌───────────▼──────────┐
                │ Worker process #1    │  ...   │ Worker process #N    │
                │ Backend interface    │        │                      │
                │  └ PyTorchBackend    │        │                      │
                └──────────────────────┘        └──────────────────────┘
```

Key decisions:

1. **Workers are OS processes speaking a framed JSON protocol over 127.0.0.1 TCP**
   (not `multiprocessing.Queue`). Reasons: works identically on Windows and
   Linux, integrates natively with asyncio streams, crash detection via EOF +
   process exit code, and a future backend (llama.cpp server, vLLM) can sit
   behind the same protocol. Messages: `hello/ready`, `load`, `unload`,
   `generate`, `cancel`, `health`, `shutdown`; worker→gateway: `token`,
   `done`, `error`, `heartbeat`.
2. **Per-worker concurrency defaults to 1.** Generation runs in a worker
   thread so the worker's event loop stays responsive to `cancel`/`health`.
   No batching is claimed. Micro-batching is an optional, separately measured
   experiment only if it shows a real gain on this CPU.
3. **Router ≠ scheduler.** The router resolves *which model/version*; the
   scheduler decides *which worker and when*. Policies implement one
   interface: `select(request, candidates) -> Worker | None`.
4. **Explicit state machines** for workers (STARTING, READY, BUSY, DRAINING,
   UNHEALTHY, STOPPED) and requests (QUEUED, ADMITTED, RUNNING, STREAMING,
   COMPLETED, FAILED, CANCELLED, TIMED_OUT). Invalid transitions raise.
5. **No partial-stream retries.** A request is retried on another worker only
   if zero tokens have been sent to the client.
6. **Registry never accepts client paths.** Admin load/unload take a
   `model_id` (+ optional version) that must already be registered; paths are
   resolved inside the configured checkpoint root and checksum-verified.

## 4. Milestone plan

| # | Milestone | Done when |
|---|---|---|
| 1 | Model & inference baseline | Tokenizer, corpus generator, model, training loop, checkpoint save/load, loss curve, param/size report, smoke test, baseline tok/s — all tested. |
| 2 | Inference API | FastAPI gateway with in-process backend first; `/v1/chat/completions` incl. SSE, `/v1/models`, health/ready, auth, rate limiting, request IDs, error schema. |
| 3 | Worker management | Worker processes, protocol, supervisor, state machine, registration, admin worker/model endpoints, SQLite registry. |
| 4 | Scheduler & routing | Bounded queues, 4 policies, priority, deadlines, admission control, resource manager. |
| 5 | Reliability | Cancellation propagation, timeouts, drain, circuit breakers, restart policy with backoff and max attempts, failure injection hooks. |
| 6 | Observability | Full metric set, JSON logs, Grafana dashboard JSON + Prometheus config. |
| 7 | Benchmarking | Async load harness (no Locust, see `docs/benchmarking.md`), experiments 1–6 saving raw data + config. |
| 8 | Release | Full test pass, reports from real runs, limitations, README. |

Each milestone ends with: tests run, prior features re-verified, docs updated,
limitations recorded in `docs/LIMITATIONS.md`.

## 5. Dependencies (minimal)

Runtime: `torch` (CPU wheel; CUDA 11.8 wheel only if verified), `fastapi`,
`uvicorn`, `pydantic`, `httpx`, `prometheus_client`, `psutil`, `pyyaml`.
Dev/benchmark: `pytest`, `pytest-asyncio`, `matplotlib` (loss/benchmark
plots), ~~`locust`~~ (not used in the end). SQLite is in the standard library.

External binaries (optional, Milestone 6): Prometheus and Grafana Windows
builds, or Docker if installed later.

## 6. Technical risks

| Risk | Severity | Mitigation |
|---|---|---|
| Python/git not installed | Blocking | Install Python 3.12 + Git via winget (needs user approval). |
| Low free RAM (~1.9 GB) | High | Default 2 workers, `torch.set_num_threads` per worker, memory-based admission control, experiments abort below a free-memory floor. |
| CPU oversubscription (N workers × torch threads > 12 logical cores) | Medium | Thread budget = cores / workers, configured explicitly; measured in Exp. 2. |
| GPU driver 462 too old for current CUDA wheels | Medium | CPU is the reference; GPU support detected at runtime, never assumed. |
| Windows `spawn` start-up cost (~2–4 s per worker importing torch) | Medium | Startup timeout configurable; readiness gate; measured in Exp. 3. |
| OneDrive syncing / locking files (venv, SQLite, results) | Medium | venv outside OneDrive; SQLite WAL in `var/` which can be excluded from sync. |
| No Docker → Prometheus/Grafana | Low | Native binaries or defer; `/metrics` is testable without them. |
| Synthetic corpus makes outputs repetitive | Low (by design) | Documented; model is a workload, not the product. |
| Timing noise on a laptop (thermal throttling, background Chrome) | Medium | Repeat runs, report variance, record machine state with each result. |
