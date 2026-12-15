# Known limitations (updated at each milestone)

## Milestone 1 — model & inference baseline

* **Model quality is not a goal.** The model learns the synthetic templates;
  it cannot answer anything outside them. See `docs/model/forge-tiny-1.0.0.md`.
* **Tokenizer saturation.** With a template corpus, BPE merges every word
  into a single token at 916 entries, below the 1,024 upper bound in the config.
* **CPU only so far.** The GTX 1650 Ti's driver (462.21) predates CUDA 12;
  a CUDA 11.8 PyTorch build was not tried. All numbers are CPU numbers.
* **Training time.** 48.2 min for 1,200 steps (~2.4 s/step) on the
  i7-10750H with 6 threads, measured while other desktop applications and
  the test suite were running. The run is not bit-reproducible across
  machines or thread counts (the corpus and tokenizer are).
* **Baseline benchmark is single-process and in-memory.** It excludes the
  gateway, queueing and IPC, which later milestones add and measure separately.
* **Laptop timing noise (all milestones).** Background load (browser) and thermal throttling
  affect measurements; available RAM was ~2 GB at inspection time.

## Milestone 2 — inference API

* **In-process execution.** Models run inside the gateway process
  (`LocalExecutor`); a crash in a backend takes the gateway down. Worker
  processes and supervision arrive in Milestone 3, behind the same
  `Executor` interface.
* **Shared torch thread pool.** `torch.set_num_threads` is process-global, so
  per-model `torch_threads` is not isolated while models share a process.
* **No real scheduler yet.** Each model has a semaphore (`max_concurrency`)
  plus a bounded waiting count (`max_waiting_per_model`); waiters are served
  in asyncio's FIFO order with no priorities. Priority and policy-based
  scheduling arrive in Milestone 4.
* **No batching.** Each generation runs alone on its slot; nothing is batched.
* **Streaming headers wait for admission.** A queued streaming request gets
  no response bytes until it starts executing, so client read timeouts must
  cover queue time.
* **Rate limiter is in-memory** and per gateway process, keyed by API-key hash.
* **The status recorded for a disconnected client** (499) is only visible in
  logs; nobody is left to receive it.
* **API subset only**: no `stop` strings, `n>1`, logprobs, tools or
  penalties; system prompts are folded into the first user turn.
* **Edge case:** if a client disconnects between admission and the first
  byte of a streaming response, the generation runs to `max_tokens` or the
  deadline before its slot is released.

## Milestone 3 — worker management

* **Interim scheduling** (superseded in M4). Requests went to the least-loaded
  worker with a free slot; when none was free they waited in a bounded list
  woken in FIFO order.
* **No hot model replacement** (resolved in M5: `/replace`). Loading a different version of a deployed
  model returns `409 version_conflict`; the old version must be unloaded
  first, so the model is briefly unavailable.
* **No automatic retry** (resolved in M5) when a worker dies before producing tokens; the
  request fails with `503 worker_failed` (retry-if-nothing-sent is Milestone 5).
* **Stuck cancellation** (resolved in M5). A slot is freed only when the worker confirms the
  request ended or the worker is declared dead. A worker that keeps sending
  heartbeats but never finishes a cancelled generation would hold its slot.
  The per-request worker execution timeout is Milestone 5.
* **Worker authentication is local-only**: the token protects against other
  local processes connecting as a worker. It is not a defence against a
  same-user attacker who can read process environments.
* **Draining blocks reads.** During `shutdown` the worker waits for
  in-flight requests before reading further frames, so a `cancel` sent
  during the shutdown grace period is not processed until the grace ends.
* **Load time includes the torch import** (~2.6 s per PyTorch worker).
* **Per-worker RAM ~229 MB**, so `workers.max_workers` defaults to 4 on this
  16 GB machine with ~2 GB free.

## Milestone 4 — scheduling, routing, admission

The M2/M3 notes on interim scheduling are superseded for workers mode. In
in_process mode the M2 semaphore still applies.

* **No preemption and no batching.** Priority orders only the queue. A running
  low-priority generation keeps its slot, and each slot runs one generation.
* **Aging is evaluated at dispatch time only.** A request's effective
  priority grows while it waits, but it is compared only when a slot frees up.
* **Queue bounds are per gateway process.** Like the rate limiter, the queue
  is in-memory, and queued requests are lost if the gateway restarts.
* **`Retry-After` is an estimate.** It uses an EMA of observed service time
  and starts at 1 s per queued request before any request has completed. Long
  and short generations share one EMA per model.
* **Resource-aware scheduling has coarse inputs.** Worker CPU% and RSS come
  from heartbeats (1 s by default), so a burst of dispatches between two
  heartbeats sees stale values. Milestone 7 found no
  benefit over least-loaded with identical workers.
* **System CPU admission is host-wide.** Other applications (browser, IDE)
  count towards `max_cpu_percent` and the memory thresholds, by design: the
  thresholds protect the machine, not only FORGE.
* **Load admission is an estimate.** It assumes every new worker needs as
  much as the largest RSS observed for that model (300 MB before any is
  observed). It does not account for memory other processes allocate during
  the load.
* **A rejected start-up load is not retried.** If memory is short at gateway
  start, the configured model stays unloaded. `/ready` reports
  `failed` with the reason, and the operator must call
  `POST /admin/models/{id}/load` later.
* **GPU telemetry is reporting only.** `nvidia-smi` is queried (5 s interval)
  for `/admin/resources`. Inference stays on the CPU (see M1).
* **Only one deployed version per model.** A pin to any other version gets
  `404 model_version_not_deployed`. Canary or side-by-side versions are not
  supported.
* **Integration tests use real processes and wall-clock timing.** Repeated
  runs on the laptop, with under 1 GB of RAM free, exposed three test-side
  problems, all now fixed:
  - test requests that finished before the test inspected the queue;
  - a test that read the worker list twice while it was changing;
  - load admission refusing test deployments, because the test config still
    estimated 300 MB per worker against the host's real free memory.

  Before those fixes, one repeated run also hit a 30 s worker start-up
  timeout under heavy memory pressure. The tests still assume a host that
  can start a Python process within a few seconds.

## Milestone 5 — reliability

* **Non-streaming requests are not retried after the first token either**,
  although the client has received nothing at that point. The rule is applied
  in the control plane, which does not know how the result is delivered.
* **A retry rejoins the queue** and can be rejected (`queue_full`) or run out
  of time there. The client then sees that error, not the worker failure.
* **Retries are not limited across requests.** If a worker dies with many
  requests, each may retry once; the circuit breaker is the only overall limit.
* **The stall timeout is one global value.** A backend that legitimately needs
  longer than `stall_timeout_s` before its first token would be cut off.
* **Recycling is per process.** With `max_concurrency > 1`, one stuck request
  costs the other requests on that worker.
* **The circuit breaker counts consecutive failures only**, not a failure
  rate, so a model failing every other request never opens it. Its state is in
  memory and per gateway process.
* **Replacement needs room for both versions** (worker slots and RAM), and is
  not persisted: a restart deploys the version in `forge.yaml` again.
* **Requests that outlast the drain are lost.** Old-version requests still
  running after `workers.drain_timeout_s` fail with `worker_failed`.
* **Some fault tests use the fake backend only.** A worker crash and a version
  switch were also checked live with the PyTorch model; stalled workers and
  the circuit breaker were not.

## Milestone 6 — observability

* **Alert thresholds are not tuned.** Each alert was shown to fire on its fault
  (low memory only in a `promtool` test), but only short runs were used, so
  false-alarm rates are unknown. No Alertmanager is configured, so alerts are
  visible in Prometheus but nobody is notified.
* **Prometheus and Grafana are not part of the test suite.** The tests check
  files and metric names; `promtool test rules` has to be run by hand.
* **In-process mode has fewer metrics.** Queue, worker, memory and model-load
  metrics come from the control plane, so they exist in workers mode only.
* **Worker memory and CPU lag by up to one heartbeat** (1 s by default).
* **Inter-token latency is measured at the gateway**, not in the worker, so it
  includes the local socket and event-loop scheduling.
* **Histograms have fixed buckets**, so percentiles are interpolated estimates.
* **Logs are not rotated or collected.** Worker logs are appended to
  `var/workers/`, and each request writes about ten lines at INFO level.
* **No distributed tracing backend** (for example OpenTelemetry). Requests are
  correlated by id in the logs.
* `/metrics` **is unauthenticated.** Restrict access to it if the gateway is
  bound to anything other than localhost.

## Milestone 7 — benchmarking

* **One machine, one tiny model, CPU only.** Clients, gateway and workers share
  the same cores. Results should not be carried over to large models or GPUs.
* **Short trials (10–20 s) and few of them (3–4).** Leaks and slow drift would
  not show, and small differences cannot be established.
* **Background activity is recorded but not detected automatically.** Host CPU
  has to be compared by hand. It forced one rerun of Experiment 1.
* **Only identical workers were compared**, so `resource_aware` was not tested
  in the situation it is meant for.
* **The memory test stays well above real exhaustion.** It shows that requests
  are refused below the floor, not that a crash was prevented.
* **Some failure tests use the fake backend**, as listed in the report.
* **The load generator is not a general tool.** It speaks just enough HTTP to
  talk to FORGE.
