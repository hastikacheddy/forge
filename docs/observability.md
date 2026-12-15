# Observability (Milestone 6)

Three parts: Prometheus metrics at `GET /metrics`, structured JSON logs that
trace each request through every stage, and a Grafana dashboard with example
alert rules.

## Metrics

`/metrics` is unauthenticated and, by default, only reachable from the local
machine (`gateway.host: 127.0.0.1`).

| What | Metric |
|---|---|
| Requests by outcome | `forge_requests_total{model,status}` |
| Active requests (queued or running) | `forge_active_requests{model}` |
| Queue depth, limit, oldest wait | `forge_queue_depth`, `forge_queue_limit`, `forge_queue_oldest_wait_seconds` |
| **Queue wait** | `forge_queue_wait_seconds` (histogram) |
| **Inference duration** | `forge_inference_duration_seconds` (histogram) |
| Time to first token (includes queue wait) | `forge_time_to_first_token_seconds` (histogram) |
| Inter-token latency | `forge_inter_token_latency_seconds` (histogram) |
| End-to-end duration, by outcome | `forge_request_duration_seconds{model,status}` (histogram) |
| Output tokens per second, overall | `rate(forge_output_tokens_total[1m])` |
| Output tokens per second, per request | `forge_request_tokens_per_second` (histogram) |
| Worker utilisation | `rate(forge_worker_busy_slot_seconds_total[1m]) / forge_worker_slots` |
| Model loading duration | `forge_model_load_duration_seconds{model,version}` (histogram) |
| Memory | `forge_worker_memory_rss_bytes`, `forge_gateway_memory_rss_bytes`, `forge_system_memory_available_bytes` |
| Worker state and restarts | `forge_worker_up`, `forge_worker_state{state}`, `forge_worker_restarts_total` |
| Timeouts | `forge_request_timeouts_total` (client deadline), `forge_worker_execution_timeouts_total` (stalled worker) |
| Rejections | `forge_request_rejections_total{reason}`, `forge_admission_rejections_total{reason}` |
| Reliability | `forge_request_retries_total`, `forge_circuit_state{state}`, `forge_circuit_opened_total`, `forge_worker_cancel_recycles_total` |

Queue time and inference time never overlap: queue wait ends, and inference
starts, when the scheduler assigns a worker. For a retried request, queue wait
runs until the last assignment, so it includes the failed attempt.

### Request outcomes

| `status` | Meaning |
|---|---|
| `success` | completed |
| `error` | accepted, then failed: worker crash or stall, backend error |
| `rejected` | refused before execution: queue full, admission, circuit open, model not loaded |
| `timeout` | the request's deadline expired |
| `cancelled` | the client disconnected |
| `client_error` | well-formed but not runnable: unknown model, context too long |

Requests that fail schema validation or authentication are not in
`forge_requests_total`; they appear in `forge_request_rejections_total` by
error code.

### Design notes

- Queue, worker and memory metrics are read from the control plane at scrape
  time, so they cannot drift from what `/admin/*` reports.
- The `model` label is the resolved model id, or `unknown`. Client-supplied
  names never become label values, so a client cannot create unlimited series.
- Refused requests finish in milliseconds. Filter `forge_request_duration_seconds`
  by `status="success"`, or an overloaded gateway will look fast.
- A worker that has not sent telemetry yet has no memory sample, rather than
  a false zero.

## Logs

One JSON object per line. The gateway logs to stdout; each worker logs to
`var/workers/<worker_id>.log`. Every line about a request has `request_id`
(also returned as `X-Request-ID`), and `worker_id` once a worker is chosen.
`correlation_id` is the client's `X-Correlation-ID`, or the request id.

| `stage` | Logged by | Lifecycle step |
|---|---|---|
| `received` | gateway | validated, id assigned |
| `routed` | control plane | model and version selected |
| `admitted` | control plane | resource check passed |
| `queued` | control plane | entered the queue, with its depth |
| `scheduled` | control plane | worker selected, with `queue_wait_s` |
| `generating` / `generated` | worker | token generation, with `generate_s` |
| `first_token` | gateway | streaming can begin, with `ttft_s` |
| `released` | supervisor | worker slot freed |
| `completed` | control plane | worker reported the result |
| `finished` | gateway | outcome, with all timings in one line |

A retry adds `retry`, then a second `queued` and `scheduled`. Refusals appear
as `error response` with the error code.

Prompts and generated text are never logged.

To follow one request across all processes, with the gateway's output saved to
`var/gateway.log`:

```powershell
Select-String -Path var\gateway.log, var\workers\*.log -Pattern "req_0123..."
```

## Prometheus and Grafana

Files:

- `observability/prometheus/prometheus.yml`: scrapes the gateway every 5 s.
- `observability/prometheus/alerts.yml`: example alerts (gateway down, model
  not serving, circuit open, repeated restarts, failure rate, queue nearly
  full, low memory). The thresholds are starting points, not tuned values.
- `observability/dashboards/forge-overview.json`: the dashboard. Edit
  `build_dashboard.py` and regenerate it; do not edit the JSON.
- `observability/grafana/provisioning/`: data source and dashboard provisioning.

Both tools have portable Windows builds (zip files) that need no installer.
Neither has to be on this machine for FORGE to run. The commands below bind them
to localhost; by default both listen on all network interfaces. Run them from
the repository root, with each program on the PATH or replaced by its full path.

Start Prometheus:

```powershell
prometheus --config.file=observability/prometheus/prometheus.yml --storage.tsdb.path=var/prometheus --web.listen-address=127.0.0.1:9090
```

Start Grafana in a second terminal, where `<grafana>` is the extracted folder:

```powershell
$env:GF_PATHS_PROVISIONING = "$PWD\observability\grafana\provisioning"
$env:FORGE_DASHBOARDS = "$PWD\observability\dashboards"
$env:GF_SERVER_HTTP_ADDR = "127.0.0.1"
& "<grafana>\bin\grafana.exe" server --homepath "<grafana>"
```

Then open <http://127.0.0.1:3000/d/forge-overview>. The first start took about
1.5 minutes in one run and 12 seconds in another. If you set `GF_PATHS_DATA`, create the folder
first: Grafana exits if it does not exist.

Alternatively, import `forge-overview.json` in the Grafana UI. The data source
must have the uid `forge-prometheus`.

To test the alert rules, from `observability/prometheus`:

```powershell
promtool test rules alerts_test.yml
```

## Verified in Prometheus and Grafana (2026-12-15)

Run with Prometheus 3.17.0 and Grafana 13.4.0 on Windows 11, with one
`forge-tiny` worker and one fake-backend worker for fault injection.

![FORGE dashboard during the check](images/grafana-dashboard.jpg)

The data source and dashboard were provisioned from the files above, and all 27
panel queries returned data. From left to right, the screenshot shows normal
traffic, a flood from 24 clients, then failures and crashes of the second model.

| Alert | Raised by | Fired |
|---|---|---|
| `ForgeQueueNearLimit` | flood from 24 clients | yes |
| `ForgeHighFailureRate` | backend errors mixed with successes | yes |
| `ForgeCircuitOpen` | 5 consecutive backend errors | yes |
| `ForgeWorkerRestarting` | repeated worker crashes | yes |
| `ForgeModelNotServing` | worker out of restarts | yes |
| `ForgeGatewayDown` | gateway stopped | yes |
| `ForgeHostMemoryLow` | not triggered live | `promtool` test only |

No alert fired during 45 s of normal traffic before the faults.

The first run exposed two defects, both fixed:

- End-to-end duration included refused requests, so it fell to almost zero
  during the flood. It is now split by outcome.
- The failure-rate alert counted refusals in its denominator, which diluted
  real failures. It now uses executed requests only.

## Live check (real `forge-tiny`, 1 worker, 2026-12-15)

17 requests with `max_tokens` 48, 16 of them sent 8 at a time. Values are
means from `/metrics`:

| Measure | Mean |
|---|---|
| Queue wait | 289 ms |
| Inference duration | 60 ms |
| Time to first token | 296 ms |
| Decode speed per request | 397 tokens/s |
| Model load | 3.2 s (one load) |

This shows why the two times are separate: almost all of the time to first
token was queueing. This is a functional check, not a benchmark; those are
in the [benchmark findings](benchmark_report.md).
