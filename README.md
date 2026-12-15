# FORGE

FORGE serves locally trained language models on one machine. It takes requests through
an OpenAI-style API, spreads them over worker processes, streams the answers, and keeps
going when a worker crashes or the machine is overloaded.

The subject is the infrastructure, not the model. The included model is deliberately
tiny (3.5 million parameters, trained from scratch in this repository) and can only
answer questions like those in its synthetic training text.

**Release 0.1.0.** Tested on Windows 11 with Python 3.12, CPU only.

## What it does

* **API:** `/v1/chat/completions` with JSON or streaming, API keys, rate limits,
  deadlines, and cancellation when a client disconnects.
* **Workers:** each runs in its own process and is watched, restarted and drained.
* **Scheduling:** a bounded queue per model and four policies (`fifo`, `least_loaded`,
  `resource_aware`, `priority`) that can be switched while running.
* **Admission control:** refuses work early when memory, CPU or the number of requests
  is over a limit.
* **Recovery:** retries on another worker, but only before the first token. Includes
  a stall timeout and a circuit breaker.
* **Model registry:** versions with checksums, and switching versions without downtime.
* **Observability:** Prometheus metrics, a Grafana dashboard, example alerts, and JSON
  logs that follow a request by its id.

It does not batch requests, use the GPU or span several machines. See the
[limitations](docs/LIMITATIONS.md).

## Measured

On a laptop with 6 cores, with this tiny model and 16 to 128 output tokens per request:

| | |
|---|---|
| Overload at 3× capacity | 15.4 answers per second within 2 s with a queue limit, 2.2 without |
| 4 workers × 1 thread or 1 worker × 6 threads | 23.3 or 8.7 requests/s, at four times the memory |
| `least_loaded` instead of `fifo` | about 20% lower median latency with two slots per worker, otherwise no difference found |
| Worker killed under load | replaced after 4.5 s; one request lost per kill |
| Version switch under load | no failed requests (6 switches, 1,284 requests) |

![Overload with and without protection](docs/benchmarks/exp6-overload.png)

The [findings](docs/benchmark_report.md) explain what these numbers do and do not show.
Raw data is in `benchmarks/results/`.

## Quick start (Windows, PowerShell)

Needs Python 3.11 or newer. Keep the virtual environment outside synced folders such as
OneDrive. On Linux the steps should be the same with `python3 -m venv` and
`source .../bin/activate`, but this has not been tested.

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
pip install -e ".[dev]" -c constraints.txt
```

Start the gateway. The trained model is included:

```powershell
$env:FORGE_API_KEYS = "dev-key"; $env:FORGE_ADMIN_API_KEYS = "dev-admin-key"; python -m apps.gateway
```

Ask something from a second terminal:

```powershell
$body = @{ model = "forge-tiny"; messages = @(@{ role = "user"; content = "What color is the sky?" }) } | ConvertTo-Json; (Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType application/json -Headers @{ Authorization = "Bearer dev-key" } -Body $body).choices[0].message.content
```

For real use, choose long random keys ([deployment](docs/deployment.md)).

## Other commands

| Command | Purpose |
|---|---|
| `python -m pytest -q` | all tests (about 8 minutes) |
| `python -m apps.benchmark run` | all benchmarks (about two hours) |
| `python -m models.training.train --config configs/train/forge-tiny.yaml` | train the model (about 50 minutes); refuses to overwrite an existing version |
| `python scripts/register_model.py --list` | registered models |

## Documentation

| | |
|---|---|
| [Technical report](docs/technical_report.md) | architecture, decisions, measurements, limitations |
| [Deployment](docs/deployment.md) | install, configure, operate, troubleshoot |
| [API](docs/api.md) | endpoints, headers, errors |
| [Benchmark findings](docs/benchmark_report.md), [results](docs/benchmarks/results.md), [method](docs/benchmarking.md) | what was measured and how to repeat it |
| [Workers](docs/workers.md), [scheduling](docs/scheduling.md), [reliability](docs/reliability.md), [observability](docs/observability.md) | how each part works |
| [Adding a backend](docs/backends.md) | interface, and how llama.cpp, MLX and vLLM would fit |
| [Model card](docs/model/forge-tiny-1.0.0.md), [first measurements](docs/milestone1_results.md) | the included model |
| [Limitations](docs/LIMITATIONS.md) | what is missing or untested |
| [Original plan](docs/00_hardware_and_plan.md) | hardware report and milestones |

## Repository

| Folder | Content |
|---|---|
| `apps/` | gateway and benchmark commands |
| `forge_core/` | configuration, control plane, scheduler, router, admission, reliability |
| `workers/` | worker process, its protocol and the supervisor |
| `backends/` | PyTorch backend, and a fake one for tests |
| `models/` | tokenizer, architecture, training, registry, trained model |
| `observability/` | metrics, dashboard, alerts |
| `benchmarks/` | experiments, load generator, raw results |
| `tests/` | unit and integration tests |

## Licence

[MIT](LICENSE)
