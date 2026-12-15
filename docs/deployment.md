# Deployment

FORGE runs on one machine. It needs no container runtime and no other service;
Prometheus and Grafana are optional.

**Tested on** Windows 11 with Python 3.12 only. The code has no Windows-only
parts, but it has not been run on Linux or macOS yet.

## Requirements

* Python 3.11 or newer (3.12 is the tested version)
* About 250 MB of RAM per PyTorch worker, plus about 230 MB for the gateway
* No GPU: inference runs on the CPU

## Install

Keep the virtual environment outside folders that are synced (OneDrive, Dropbox).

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
pip install -e . -c constraints.txt
```

`constraints.txt` holds the versions FORGE was tested with. Leave it out to get
the newest ones. Install with `-e`: configuration and the model are read from the
repository folder.

## Start

Keys come from environment variables only. Use long random values:

```powershell
$env:FORGE_API_KEYS = python -c "import secrets; print(secrets.token_urlsafe(32))"
```

```powershell
$env:FORGE_ADMIN_API_KEYS = python -c "import secrets; print(secrets.token_urlsafe(32))"
```

```powershell
python -m apps.gateway
```

The gateway refuses to start without keys. `GET /ready` returns `200` once every
configured model is loaded, usually after a few seconds, or `503` with the reason.

Stop it with Ctrl+C. Workers are stopped with it. If the gateway is killed, its
workers notice the lost connection and exit by themselves.

## Configuration

Settings are in `configs/forge.yaml`. A misspelt setting stops the start-up with
an error. Environment variables override the file:

| Variable | Meaning |
|---|---|
| `FORGE_API_KEYS` | client keys, comma-separated |
| `FORGE_ADMIN_API_KEYS` | admin keys, comma-separated |
| `FORGE_CONFIG` | path of the YAML file |
| `FORGE_HOME` | base folder for relative paths (default: the repository) |
| `FORGE_HOST`, `FORGE_PORT` | address to listen on (default `127.0.0.1:8000`) |
| `FORGE_LOG_LEVEL` | for example `INFO` |
| `FORGE_EXECUTION_MODE` | `workers` or `in_process` |
| `FORGE_AUTH_ENABLED` | `false` turns authentication off; for local experiments only |

Settings most likely to need changing:

| Setting | Consider |
|---|---|
| `models[].replicas`, `torch_threads` | Many workers with few threads are faster for this small model but need more memory. See the [benchmark findings](benchmark_report.md). |
| `workers.max_workers` | Upper limit across all models. A version switch needs room for both versions. |
| `scheduler.max_queue_per_model` | Longer queue: fewer refusals, longer waits. |
| `admission.min_available_memory_mb` | New work is refused when the machine has less free memory than this. |
| `rate_limit` | 120 requests per minute and key by default, which is low for load tests. |

## Before exposing it to a network

FORGE listens on `127.0.0.1` by default and is meant to stay there. It has had no
security review. If you change the address:

* Put a reverse proxy with TLS in front. FORGE speaks plain HTTP, so keys would
  otherwise be readable on the network.
* Restrict `/metrics`, `/health` and `/ready`. They need no key, and `/metrics`
  shows model names and traffic.
* Do not let the proxy buffer responses, or streaming stops working.

## Add a model version

Models are found by id and version below `models/checkpoints`, never by a path sent
by a client.

1. Set a new `version` in a copy of `configs/train/forge-tiny.yaml` and train it:
   `python -m models.training.train --config <file>`
2. Register it: `python scripts/register_model.py forge-tiny <version>`
3. Switch without downtime (admin key):
   `POST /admin/models/forge-tiny/replace` with `{"version": "<version>"}`
4. Update `configs/forge.yaml`, or a restart brings the old version back.

Step 3 returns `503 model_replace_failed` and keeps the old version if the new one
does not start.

## State, logs and backup

| Path | Content | If deleted |
|---|---|---|
| `models/checkpoints/` | model files with checksums | models are gone; back this up |
| `var/registry.db` | registered versions | rebuilt for the models in `forge.yaml`; register others again |
| `var/workers/*.log` | worker logs (JSON lines) | nothing lost but history |

The gateway logs to standard output. Logs are not rotated. Queues and rate limits
are in memory, so a restart loses waiting requests.

## Monitoring

[`observability.md`](observability.md) explains how to connect Prometheus and
Grafana and describes the example alerts.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `/ready` says `insufficient_memory` | Not enough free RAM for the configured workers. Free some or lower `replicas`, then load the model through the admin API or restart. |
| `503 resource_exhausted` | The machine is below the memory or above the CPU limit, possibly because of other programs. `GET /admin/resources` shows the values. |
| `503 queue_full` or `overloaded` | More requests than the workers can handle. Wait for `Retry-After`. |
| `429 rate_limited` | The limit per key in `rate_limit`. |
| A worker stays `STOPPED` | It used up its restarts. See `last_error` in `GET /admin/workers` and the worker's log, then load the model again. |

## Docker

There is no Dockerfile. Docker was not available on the development machine, and an
untested one would not be worth much. Nothing in FORGE depends on Docker.
