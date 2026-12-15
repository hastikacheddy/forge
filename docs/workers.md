# Worker management (Milestone 3)

## Processes and protocol

```
gateway process                                         worker process (one per replica)
┌───────────────────────────────────────────┐          ┌──────────────────────────────────┐
│ ControlPlane ── Deployment(model, version)│          │ WorkerRuntime (asyncio)          │
│      │            └ WorkerHandle × N      │  TCP     │  ├ heartbeat task                │
│ Supervisor ── listens 127.0.0.1:<random> ◄├──────────┤  ├ frame reader / ordered sender │
│      └ lifecycle task per worker          │ framed   │  └ ThreadPool: backend.load /    │
│ ModelRegistry (SQLite)                    │  JSON    │     backend.generate             │
└───────────────────────────────────────────┘          └──────────────────────────────────┘
```

* Workers are launched with `subprocess.Popen` (`python -m workers.runtime`),
  in their own process group, with stdout/stderr going to
  `var/workers/<worker_id>.log` as JSON lines tagged with `worker_id`.
* The **worker connects to the supervisor**, never the other way round. Its
  first frame is `hello` carrying a per-incarnation random token, which it
  receives through the `FORGE_WORKER_TOKEN` environment variable (not the
  command line). Connections with an unknown id, wrong token or wrong
  protocol version are dropped.
* Client and admin API keys are stripped from the worker's environment.
* Frames are 4-byte length + JSON with a 1 MiB cap (`workers/protocols/framing.py`).
* A worker exits when its control connection closes, so a crashed or killed
  gateway leaves no orphan processes. This was checked by hard-killing a
  live gateway.

## Worker states

| State | Meaning | Accepts work |
|---|---|---|
| STARTING | process launched; waiting for `hello` then `loaded` | no |
| READY | loaded with at least one free slot | yes |
| BUSY | loaded, all `max_concurrency` slots in use | no |
| DRAINING | stop requested; in-flight requests finishing | no |
| UNHEALTHY | failure detected; process being killed | no |
| STOPPED | no process | no |

Allowed transitions are enforced in `workers/supervisor/state.py`, and any
other transition raises `InvalidTransition`. The last 50 transitions per
worker are kept, and the last 5 are shown in `/admin/workers`.

## Failure detection

| Failure | How it is detected | Then |
|---|---|---|
| Process exits (crash, external kill) | `Popen.poll()` every 100 ms, plus EOF on the socket | UNHEALTHY → restart policy |
| Process hangs (alive, silent) | no frame for `heartbeat_timeout_s` (heartbeats every `heartbeat_interval_s`) | kill → restart policy |
| Too slow to start | no `hello` + `loaded` within `startup_timeout_s` | kill → restart policy |
| Exits during start-up | `poll()` while starting | restart policy |
| Model load error (bad checkpoint, load exception) | worker sends `load_failed` | STOPPED, **not retried** (deterministic) |
| Inference exception | worker sends `error` for that request | request fails with 500; worker stays READY |

In-flight requests on a failed worker end with `503 worker_failed`. A
stream that already sent tokens ends with an SSE error event and is never
retried.

## Restart policy

At most `restart.max_restarts` restarts per sliding `restart.window_s`,
with exponential backoff (`backoff_initial_s · 2^(n-1)`, capped at
`backoff_max_s`). Once the budget is spent the worker stays STOPPED until
an operator reloads the model, so there is no restart loop. Tested with a
worker that crashes on every load: 1 start + `max_restarts` restarts, then
STOPPED.

## Model lifecycle

* **Registry** (`models/registry/registry.py`, SQLite at `var/registry.db`):
  model id, version, architecture, artifact path (relative to the checkpoint
  root), tokenizer file, config, parameter count, checkpoint size, context
  length, training metadata, SHA-256 checksum, registration time and status
  (`validated` / `invalid` / `retired`).
  Registration verifies every checksum in the artifact's metadata. Versions
  are immutable. Checksums are verified again before every load, and a
  mismatch marks the version `invalid`.
* **Load** (`POST /admin/models/{id}/load`) resolves `(id, version)` through
  the registry and never a client path. It starts `replicas` workers within
  `workers.max_workers`. It is idempotent: loading a loaded or loading
  version returns its state. Loading a different version while one is
  deployed returns `409 version_conflict`; hot replacement is not
  implemented yet.
* **Unload** drains by default: workers go to DRAINING, in-flight requests
  finish (up to `drain_timeout_s`) and new ones get 503. Then `shutdown` is
  sent and the process is killed after `shutdown_grace_s` if needed.
  Unloading a model that isn't loaded returns `not_loaded`.

## Measured on the reference machine (live run, trained `forge-tiny`, 2 replicas)

| | |
|---|---|
| Gateway start → `/ready` with 2 PyTorch workers | ~6 s |
| Worker model load (including torch import) | 2.6 s each |
| Worker RSS after load | ~229 MB each |
| External hard kill → failure visible in `/admin/workers` | 0.27 s |
| External hard kill → replacement worker READY | 3.6 s |
| Unload (2 workers, idle, with drain) | 0.64 s |
| Load (2 replicas, `wait: true`) | 3.18 s |

Single observations from one run, not benchmarks. Experiments 3 and 4
(Milestone 7) will measure these with repetitions.

## Slot release order

A worker frees a request's slot *before* it sends the final `done` or `error`
message, in one event-loop step. Until Milestone 6 the order was reversed, so
on a busy host the control plane could dispatch the next request too early and
have it refused with `503 worker_busy`. `tests/unit/test_worker_runtime.py`
covers this.
