# FORGE — local-first LLM orchestration & inference management

FORGE is an orchestration platform for serving locally trained language
models: gateway, control plane, model registry, worker supervision, scheduling,
admission control, streaming, failure recovery and observability. The language
model is a deliberately small workload (~3.5M parameters) trained from scratch
in this repository. The engineering focus is the infrastructure around it.

Design, hardware report and risks: [`docs/00_hardware_and_plan.md`](docs/00_hardware_and_plan.md).
Known limitations: [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## Status

Only features that are implemented **and tested** are listed as done.

| Milestone | State |
|---|---|
| 1. Model & inference baseline | done (see below) |
| 2. Inference API (gateway, SSE) | done, in-process execution (see [`docs/api.md`](docs/api.md)) |
| 3. Worker management | done (see [`docs/workers.md`](docs/workers.md)) |
| 4. Scheduler & routing | done (see [`docs/scheduling.md`](docs/scheduling.md)) |
| 5. Reliability | done (see [`docs/reliability.md`](docs/reliability.md)) |
| 6. Observability | done; dashboard and alerts checked in Prometheus and Grafana (see [`docs/observability.md`](docs/observability.md)) |
| 7. Benchmarking | done (see [findings](docs/benchmark_report.md) and [how to run them](docs/benchmarking.md)) |
| 8. Release | not started |

### Milestone 1 contents

* `models/training/corpus.py`: seeded synthetic corpus generator (stories + chat transcripts).
* `models/tokenizer/bpe.py`: byte-level BPE (train / encode / decode / streaming decoder).
* `models/tokenizer/chat.py`: chat template shared by training and inference; client text cannot inject control tokens.
* `models/architecture/transformer.py`: decoder-only Transformer with a KV cache.
* `models/architecture/generation.py`: sampling (greedy / temperature / top-k / top-p / seed), stop tokens, cancellation hook.
* `models/registry/artifact.py`: weights, tokenizer, config and metadata saved separately, with SHA-256 verification on load.
* `models/training/train.py`: reproducible training from `configs/train/forge-tiny.yaml`.
* `scripts/smoke_test.py`, `scripts/model_card.py`, `benchmarks/experiments/baseline_inference.py`.

### Milestone 2 contents

* `apps/gateway/`: FastAPI gateway. `/health`, `/ready`, `/metrics`, `/v1/models` and `/v1/chat/completions` (JSON and SSE).
* API-key auth (keys from env only), per-key token-bucket rate limiting, server request IDs plus client correlation IDs, one error schema.
* Per-request deadlines (`X-Forge-Timeout`), client-disconnect cancellation down to the backend, bounded waiting with `503` + `Retry-After`.
* `backends/base.py`: backend interface; `backends/pytorch_backend/`: the first implementation.
* `forge_core/execution/`: the `Executor` interface the gateway depends on, and the in-process `LocalExecutor`.
* Structured JSON logs with request and correlation IDs; an initial set of Prometheus metrics that keeps queue wait separate from inference time.

### Milestone 3 contents

* `workers/runtime/`: the inference worker process. It loads one model through the backend interface, streams tokens, honours `cancel`, sends heartbeats and exits if the control plane goes away.
* `workers/protocols/framing.py`: length-prefixed JSON protocol; workers dial in and authenticate with a per-incarnation token.
* `workers/supervisor/`: explicit worker state machine (STARTING/READY/BUSY/DRAINING/UNHEALTHY/STOPPED). Covers start-up timeout, heartbeat-based hang detection, crash detection, restart with backoff and a restart budget, graceful drain and shutdown.
* `models/registry/registry.py`: SQLite model registry with checksum verification at registration and before every load, and immutable versions.
* `forge_core/control_plane/`: deployments of N workers per model behind the gateway's `Executor` interface; `execution.mode: workers` is now the default.
* Admin API: `/admin/workers`, `/admin/queue`, `/admin/models`, `POST /admin/models/{id}/load|unload` (idempotent).
* `backends/fake_backend.py`: deterministic backend with fault injection (crash, inference error, slow or failing load) for orchestration tests.

### Milestone 4 contents

* `forge_core/scheduler/`: a bounded queue per model with four deterministic policies: `fifo`, `least_loaded` (default), `resource_aware`, and `priority` with aging. The policy can be switched live (`PUT /admin/scheduler`). A full queue gets `503 queue_full` with `Retry-After`; a request that waits past its deadline gets `504`.
* `X-Forge-Priority` request header (0–9); client keys are clamped to a configurable maximum.
* `forge_core/router/`: routing with aliases and `model@version` pins, plus early rejection of requests that cannot run (not loaded, unavailable, `max_tokens` over the context length).
* `forge_core/resource_manager/`: host monitor (psutil, plus `nvidia-smi` when present) and admission control for requests (`resource_exhausted`, `overloaded`) and model loads (`409 insufficient_memory`). `GET /admin/resources` exposes both.

### Milestone 5 contents

* Retry on another worker, only while no token has been produced; never after partial output.
* Stall timeout for running requests, and recycling of workers that do not confirm a cancel.
* `forge_core/reliability/`: per-model circuit breaker (`503 circuit_open` with `Retry-After`).
* `POST /admin/models/{id}/replace`: switch to another registered version without downtime; rolls back if the new version does not start.

### Milestone 6 contents

* `observability/metrics/`: request metrics (queue wait and inference time kept separate) and a collector that reads queue, worker, memory and reliability state at scrape time.
* Request tracing in JSON logs: each lifecycle stage has a line with the request id, in the gateway and in the worker. Prompts and outputs are never logged.
* `observability/dashboards/`, `observability/prometheus/`, `observability/grafana/`: Grafana dashboard, scrape config, example alerts with rule tests, and provisioning.

### Milestone 7 contents

* `apps/benchmark/`: `python -m apps.benchmark run` runs six experiments against real gateway processes; `report` rebuilds every table and chart from the saved raw data.
* `benchmarks/harness/`: load generator (closed and open loop), gateway launcher, recorder, statistics. It measures its own delay and warns if that could distort a result.
* `benchmarks/experiments/`: scheduling, concurrency, model lifecycle, failure recovery, streaming, admission control.
* `benchmarks/results/`: raw measurements, configuration and machine details of the published runs.

## Setup (Windows 11, PowerShell)

Requires Python 3.11+. Keep the virtual environment **outside** OneDrive-synced folders.

```powershell
py -3.12 -m venv $env:USERPROFILE\.venvs\forge
```

```powershell
& $env:USERPROFILE\.venvs\forge\Scripts\Activate.ps1
```

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```powershell
pip install -e ".[dev]"
```

On Linux, the same commands work with `python3 -m venv` and `source .../bin/activate`.

## Usage

```powershell
python -m models.training.train --config configs/train/forge-tiny.yaml
```

```powershell
python scripts/smoke_test.py
```

```powershell
python scripts/model_card.py
```

```powershell
python benchmarks/experiments/baseline_inference.py --threads 1 2 6 --repeats 5
```

```powershell
python -m apps.benchmark run
```

```powershell
python scripts/register_model.py forge-tiny 1.0.0
```

```powershell
$env:FORGE_API_KEYS = "dev-key"; $env:FORGE_ADMIN_API_KEYS = "dev-admin-key"; python -m apps.gateway
```

```powershell
python -m pytest -q
```
