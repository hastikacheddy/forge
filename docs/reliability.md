# Reliability (Milestone 5)

Applies to `execution.mode: workers`. Worker crash detection, restart with
backoff and the restart budget are described in [`workers.md`](workers.md);
this page covers what happens to the *requests*, and version changes.
Settings live under `reliability:` in `configs/forge.yaml`.

## Retries

A request is re-dispatched to another worker only if **no token has been
produced** for it. After the first token a retry would restart the generation,
not continue it, so the request fails with an error instead.

To make this possible the control plane holds back the `Started` event until
the first token (or the end of the generation) arrives. Until then the gateway
has sent no status line, header or chunk, so a retry is invisible to the client.

| Failure | Retried before the first token | Counts towards the circuit |
|---|---|---|
| `worker_failed` (process died, connection lost) | yes | yes |
| `worker_timeout` (stalled, see below) | yes | yes |
| `worker_unavailable`, `worker_busy`, `model_not_loaded` (worker refused) | yes | yes |
| `backend_error`, `inference_error` | no, likely to repeat | yes |
| client errors, deadlines, cancellations, admission and queue rejections | no | no |

- At most `max_retries` retries (default 1), always within the request's
  original deadline.
- A retry goes through the scheduler queue again, behind requests already
  waiting under the oldest-first policies. It can therefore itself be rejected
  with `queue_full`.
- Each attempt has its own id on the worker protocol, so a late message from
  an abandoned attempt cannot leak into the retry.
- The rule does not distinguish streaming from non-streaming requests: a
  non-streaming request that had produced tokens is not retried either.

## Execution timeouts and stuck workers

Heartbeats prove that a worker process is alive, not that a generation is
progressing. Two timers cover that gap:

1. **Stall timeout** (`stall_timeout_s`, 30 s). If the worker sends nothing
   for a running request for this long, the attempt ends with
   `503 worker_timeout` (or is retried) and a cancel is sent.
2. **Cancel grace** (`cancel_grace_s`, 5 s). After *any* cancel (stall,
   deadline, client disconnect) the worker must confirm that the request
   ended. If it does not, the worker is killed and restarted, which frees the
   slot. This counts against its restart budget like a crash.

Recycling kills the whole process, so with `max_concurrency > 1` the other
requests on that worker are lost too (and retried if they had no tokens yet).

## Circuit breaker

There is one breaker per model.

```
CLOSED ──failure_threshold consecutive failures──► OPEN ──open_s elapsed──► HALF_OPEN
  ▲                                                 ▲                          │
  └────────────── probe succeeded ──────────────────┴────── probe failed ──────┘
```

While open, requests get `503 circuit_open` with `Retry-After` at once,
instead of queueing behind a failing model. When half-open, up to
`half_open_max` probe requests pass. A probe that ends without saying anything
about model health (client cancelled, deadline) leaves the state unchanged.
One completed request resets the failure count. A successful version
replacement resets the breaker.

## Hot model replacement

`POST /admin/models/{id}/replace` with `{"version": "2.0.0"}` switches a
deployed model to another registered version without an unavailable window:

1. The new version's checksum is verified and its workers start *beside* the
   old ones (state `staging` in `GET /admin/models`).
2. When every new worker is READY, the deployment is switched in one step.
   Queued and new requests go to the new version.
3. Requests already running finish on the old workers, which then stop. The
   drain is bounded by `workers.drain_timeout_s`.

If any new worker fails to load, or they are not all ready within `timeout_s`,
the new workers are stopped, the call returns `503 model_replace_failed` and
the old version keeps serving.

Both versions run at the same time during the switch, so it needs spare worker
slots (`409 worker_limit`) and memory (`409 insufficient_memory`). With the
default `max_workers: 4`, two replicas can be replaced by two.

The change is not written to `forge.yaml`: after a gateway restart the
configured version is deployed again.

## Inspection

`GET /admin/queue` adds two objects per model:

- `circuit`: `state`, `consecutive_failures`, `opened_total`, `rejected_total`,
  `last_failure`;
- `reliability`: `retries_total`, `retry_successes_total`,
  `worker_timeouts_total`, `cancel_recycles_total`.

## Live check (real `forge-tiny`, 2026-12-15)

Default configuration (2 workers), rate limiting off, 3 clients sending
requests continuously:

- **Worker killed from outside:** it was serving again after 6.7 s. Up to then
  77 of 78 requests succeeded. One got a 503 and was not retried, which is
  the rule once tokens have been produced.
- **Version switch:** `1.0.0` was replaced by `1.0.1` (the same weights saved
  under a new version). The new workers were ready after 7.7 s, and all 134
  requests during and after the switch succeeded.
- No worker processes were left after shutdown.

Stalled workers and the circuit breaker were tested with the fake backend only.

## Tests

- `tests/unit/test_reliability.py`: breaker transitions with a fake clock, and
  the retry rule with scripted worker messages (no timing involved).
- `tests/integration/test_reliability_e2e.py`: real worker processes with the
  fake backend. Covers a crash before and after the first token, a hung worker
  that ignores cancellation, breaker open and recovery, replacement under
  continuous load, and a failed replacement.
