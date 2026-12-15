# Scheduling, routing and admission (Milestone 4)

Applies to `execution.mode: workers`. The in-process mode (`in_process`) keeps
its simple per-model semaphore and is not affected.

A chat request goes through four stages before it reaches a worker. Each
stage can reject it with a distinct error code:

```
request ─► router ─► admission ─► scheduler queue ─► worker slot ─► worker process
            │           │              │
            │           │              ├─ 503 queue_full (+Retry-After)
            │           │              └─ 504 deadline_exceeded (expired while queued)
            │           ├─ 503 overloaded          (max_in_flight)
            │           └─ 503 resource_exhausted  (memory / CPU thresholds, +Retry-After)
            ├─ 404 model_not_found / model_version_not_deployed
            ├─ 503 model_not_loaded / model_unavailable
            └─ 400 context_length_exceeded
```

## Router (`forge_core/router/router.py`)

The `model` field is resolved in this order:

1. Parse `name` or `name@version`. Both parts must match the registry
   identifier pattern `^[a-z0-9][a-z0-9._-]{0,63}$`; a bare trailing `@` is
   rejected.
2. Resolve aliases from `routing.aliases` (for example `default: forge-tiny`).
3. The model must be deployed (loaded). If it is registered but not loaded,
   the result is `503 model_not_loaded`; if it is unknown, `404 model_not_found`.
4. A pinned version must equal the deployed version, otherwise the result is
   `404 model_version_not_deployed`. Only one version per model is deployed
   at a time.
5. The deployment must have live workers and must not be unloading
   (`503 model_unavailable`).
6. A pre-check: `max_tokens` must be smaller than the model's context length
   (`400 context_length_exceeded`). The exact prompt+completion check still
   happens in the worker after tokenisation.

The response's `model` field echoes what the client sent (alias or pin).

## Admission control (`forge_core/resource_manager/`)

`ResourceMonitor` samples the host with psutil every
`resources.sample_interval_s`:

- available and used memory;
- system CPU, averaged over `resources.cpu_window_s`;
- the gateway's RSS.

Worker RSS and CPU come from the workers' own heartbeats. GPU memory and
utilisation come from `nvidia-smi` when it is present
(`resources.gpu: auto`). GPU data is reported only: inference is CPU-only on
the target machine.

A new request is rejected before it is queued when any of these holds:

| Condition | Error |
|---|---|
| running + queued requests ≥ `admission.max_in_flight` | `503 overloaded` |
| available memory < `min_available_memory_mb` | `503 resource_exhausted` |
| memory used % > `max_memory_percent` | `503 resource_exhausted` |
| averaged CPU % > `max_cpu_percent` | `503 resource_exhausted` |

Model loads (`POST /admin/models/{id}/load`) are admitted only if enough
memory would remain after starting the replicas:

```
available − replicas × per-worker estimate ≥ min_available_memory_mb
```

The per-worker estimate is the largest RSS observed from that model's workers
so far, or `worker_memory_estimate_mb` before any has been observed. A load
that fails this check gets `409 insufficient_memory`. Rejections are counted
by reason in `GET /admin/resources`.

## Scheduler (`forge_core/scheduler/`)

There is one bounded queue per model. Every request passes through the queue,
even one that could start at once, so the active policy decides all ordering.
Dispatch runs when:

- a request is enqueued;
- a worker frees a slot or changes state;
- the policy is switched.

A dispatched request holds a worker slot until the worker reports a terminal
message (done or error) or the worker is declared dead. This is the same slot
accounting as in M3.

**Bounds.** At most `max_queue_per_model` requests may *wait* per model and
`max_queue_total` across all models. A request that gets a slot immediately
never counts against these bounds. When a queue is full, the request is
rejected at once with `503 queue_full`. The `Retry-After` header is estimated as:

```
ceil(EMA(service time) × (waiting + 1) / slots)
```

The service-time EMA uses α = 0.2 and starts at 1 s until a request has
completed.

**Deadlines.** A queued request waits only until its deadline: `X-Forge-Timeout`,
capped at `gateway.max_request_timeout_s`. After that it is removed from the
queue and gets `504 deadline_exceeded`. A client that disconnects while
queued is removed too. A slot granted in the same instant that its client
disappears is released straight away.

### Policies

All policies are deterministic. Ties are broken by enqueue order or worker id,
never randomly. Switch the policy live with
`PUT /admin/scheduler {"policy": "..."}` (admin key).

| Policy | Which request next | Which worker |
|---|---|---|
| `fifo` | oldest | lowest worker id (no load awareness; baseline) |
| `least_loaded` (default) | oldest | lowest active/capacity, then fewest completed |
| `resource_aware` | oldest | lowest score: `load_w·active/cap + cpu_w·cpu%/100 + mem_w·rss/rss_ceiling`; workers above the RSS/CPU ceilings are skipped while any other worker is free; workers with no telemetry yet score as idle |
| `priority` | highest effective priority, FIFO within a level | least-loaded |

### Priority

- **Header.** The request priority comes from `X-Forge-Priority` (0–9, higher
  runs first; `scheduler.priority.default` when the header is absent).
- **Clamping.** Client keys are clamped to `max_client` (default 7). Admin
  keys may use up to 9. A non-integer value gets `400`.
- **Aging.** Effective priority = `priority + waited_s / aging_s`, so a
  low-priority request cannot be starved forever. Set `aging_s: 0` to turn
  aging off.
- **No preemption.** Priority only orders the queue; a running generation is
  never preempted.

## Admin endpoints

| Endpoint | Purpose |
|---|---|
| `GET /admin/queue` | Per model: waiting, waiting_by_priority, oldest_wait_s, dispatched / rejected / expired totals, mean queue wait, EMA service time |
| `GET /admin/scheduler` | Current policy and settings |
| `PUT /admin/scheduler` | `{"policy": "fifo" \| "least_loaded" \| "resource_aware" \| "priority"}` |
| `GET /admin/resources` | System snapshot, per-worker RSS/CPU, totals, admission thresholds and rejection counts |

## Logging

Each request logs the stages it passes through, with the request id:

- `request scheduled`: model, worker, policy, `queue_wait_s`;
- `request completed on worker`: `finish_reason`, `completion_tokens`,
  `exec_s`.

## Live check (real `forge-tiny`, 2026-12-15)

Run on the development laptop while a browser held most of the RAM, so the
host had 0.3–2 GB free.

**Run conditions.** A scratch copy of `configs/forge.yaml` was used with:

- 1 replica;
- `min_available_memory_mb: 256`;
- `max_memory_percent: 95`.

**Run 1 (gateway started, worker ready in 12.5 s).** Each phase sent 8
concurrent non-streaming requests with `max_tokens` 48:

| Phase | Result | Wall time | Worker EMA service time |
|---|---|---|---|
| `fifo` | 8/8 OK | 1.87 s | 0.11 s |
| `least_loaded` | 8/8 OK | 2.06 s | 0.13 s |
| `resource_aware` | 8/8 OK | 2.42 s | 0.15 s |
| `priority` | 2 OK, 6 × `503 resource_exhausted` | 1.57 s | 0.16 s |

During the `priority` phase, host memory use rose to 96.6%, so admission
rejected new requests as designed. `GET /admin/resources` counted 10
`memory_percent` rejections. With a single worker, the worker-choice part of
the policies has no effect, so the wall-time differences between policies say
nothing about the policies.

**Start-up loads.** With the default config (2 replicas, 512 MB floor),
start-up was refused twice with `insufficient_memory`:

- 883 MB available → 283 MB projected;
- later, ~280 MB available → −20 MB projected.

`/ready` reported the reason.

**Priority, verified later the same day** with about 4.7 GB free, the default
configuration (2 workers) and `policy: priority`. In each of 3 trials, 10
requests at priority 5 were queued first, then one at 0 and one at 9. The
priority 9 request finished third every time, right after the two already
running. The priority 0 request was last in two trials and second to last in
one, where it (8 tokens) overtook a 120-token request on the other worker.

**Client latency.** In run 1 the minimum client-side latency was about 1.2 s,
against a service time of about 0.13 s. That test opened a new `httpx` client
per request. In the M6 live check, with one reused client, 16 requests
finished in 0.94 s and an unqueued request got its first token after 11 ms.
Milestone 7 confirmed the cause: creating an `httpx` client per request adds
about 0.3 s outside the gateway, reusing one about 5 ms
([findings](benchmark_report.md)).

## Tests

- `tests/unit/test_scheduling.py` covers:
  - the policies, the scheduler with fake workers, the router and admission,
    all with synthetic inputs;
  - a live monitor sample.
- `tests/integration/test_scheduling_e2e.py` runs through the gateway with
  real worker processes and the fake backend. It covers:
  - completion order under `priority` and under `fifo`;
  - switching the policy live;
  - client priority clamping;
  - queue saturation (`queue_full` with Retry-After);
  - queue deadline;
  - aliases and version pins;
  - memory and in-flight admission;
  - load rejection;
  - `/admin/resources`.
