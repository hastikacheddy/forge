# FORGE gateway API (Milestones 2–5)

FORGE implements a **subset** of the OpenAI chat-completions interface. It
does not claim full compatibility; unsupported features are rejected with
`400 invalid_request` rather than silently ignored.

## Authentication

`Authorization: Bearer <key>`. Keys come only from environment variables:

| Variable | Scope |
|---|---|
| `FORGE_API_KEYS` | client: `/v1/*` |
| `FORGE_ADMIN_API_KEYS` | admin + client: `/admin/*` and `/v1/*` |

`/health`, `/ready` and `/metrics` are unauthenticated (local probes and
scraping). Auth can be disabled for local experiments with
`FORGE_AUTH_ENABLED=false`; the gateway refuses to start with auth enabled
and no keys.

## Common headers

| Header | Direction | Meaning |
|---|---|---|
| `X-Request-ID` | response | Server-generated unique id; also in every error body and log line. |
| `X-Correlation-ID` | request → response | Client trace id (`[A-Za-z0-9._:-]{1,128}`); defaults to the request id. |
| `X-Forge-Timeout` | request | Per-request deadline in seconds, capped by `gateway.max_request_timeout_s`. Default `gateway.request_timeout_s`. |
| `X-Forge-Priority` | request | Integer 0–9, higher runs first under the `priority` policy (default `scheduler.priority.default`). Client keys are clamped to `scheduler.priority.max_client`; admin keys may use up to 9. Non-integer → `400`. See [`scheduling.md`](scheduling.md). |
| `Retry-After` | response | On `429`, `503 overloaded`, `503 queue_full` and `503 resource_exhausted`. |

## Error format

```json
{"error": {"type": "overloaded_error", "code": "overloaded", "message": "...", "request_id": "req_..."}}
```

| HTTP | code | When |
|---|---|---|
| 400 | `invalid_request` | Schema violation, unsupported parameter, bad header |
| 400 | `context_length_exceeded` | prompt tokens + `max_tokens` > model context (workers mode also pre-checks `max_tokens` ≥ context before queueing) |
| 401 | `missing_api_key` / `invalid_api_key` | |
| 403 | `insufficient_permissions` | client key on an admin endpoint |
| 404 | `model_not_found` / `not_found` | |
| 404 | `model_version_not_deployed` | `model@version` pins a version that is not the deployed one |
| 409 | `insufficient_memory` | model load would leave less than `admission.min_available_memory_mb` |
| 429 | `rate_limited` | token bucket per API key |
| 503 | `overloaded` | in_process: slots busy and waiting list full; workers: `admission.max_in_flight` reached |
| 503 | `queue_full` | workers mode: the model's (or the global) scheduler queue is full |
| 503 | `resource_exhausted` | workers mode: host memory/CPU above admission thresholds |
| 503 | `worker_failed` / `worker_timeout` | worker died or stalled and the request could not be retried (see [`reliability.md`](reliability.md)) |
| 503 | `circuit_open` | the model failed repeatedly; `Retry-After` says when to try again |
| 503 | `model_replace_failed` | the new version did not start; the old one is still serving |
| 503 | `model_unavailable` | model failed to load / gateway stopping |
| 504 | `deadline_exceeded` | deadline hit while queued or generating (non-streaming) |
| 500 | `internal_error` / `inference_error` | |

## Endpoints

### `GET /health`
Liveness. Always `200 {"status": "ok"}` while the process serves HTTP.

### `GET /ready`
`200` when every configured model is loaded, else `503`. Body lists model states; when a configured
model's start-up load was rejected (for example `insufficient_memory`), `errors` says why.

### `GET /metrics`
Prometheus text format. Current series: `forge_requests_total{model,status}`,
`forge_active_requests`, `forge_queue_wait_seconds`,
`forge_time_to_first_token_seconds`, `forge_inter_token_latency_seconds`,
`forge_inference_duration_seconds` (excludes queue wait),
`forge_request_duration_seconds` (end to end), `forge_output_tokens_total`,
`forge_request_timeouts_total`, `forge_request_rejections_total{reason}`.

### `GET /v1/models`
Loaded models, OpenAI list format plus `version`, `context_length`, `parameter_count`.

### Admin endpoints (admin key; `execution.mode: workers`, otherwise `501`)

| Endpoint | Body (all optional) | Result |
|---|---|---|
| `GET /admin/workers` | | Per worker: state, pid, incarnation, restarts, active and completed requests, heartbeat age, RSS, CPU, load time, last error and exit code, recent transitions |
| `GET /admin/queue` | | Per model: active, capacity, policy, waiting (and by priority), oldest wait, dispatched / rejected / expired totals, mean queue wait, EMA service time, circuit state, retry and timeout counters |
| `GET /admin/scheduler` | | Current policy, queue bounds, priority and resource-aware settings |
| `PUT /admin/scheduler` | `{"policy"}` | Switch policy live: `fifo`, `least_loaded`, `resource_aware`, `priority`; unknown → `400` |
| `GET /admin/resources` | | Host memory/CPU (and GPU via `nvidia-smi` if present), gateway RSS, per-worker RSS/CPU, totals, admission thresholds and rejections by reason |
| `GET /admin/models` | | Registry records with runtime deployment state |
| `POST /admin/models/{id}/load` | `{"version", "replicas", "wait", "timeout_s"}` | `200 loaded`/`already_loaded`, `202 loading`; `404 model_not_found`, `409 model_invalid` / `version_conflict` / `worker_limit` / `unload_in_progress` / `insufficient_memory`, `503 model_load_failed` (with `wait`) |
| `POST /admin/models/{id}/replace` | `{"version"}` required; `replicas`, `timeout_s` optional | Zero-downtime version switch; waits for the outcome. `200 replaced`/`already_deployed`; `404 model_not_found`, `409 model_not_deployed` / `model_invalid` / `worker_limit` / `insufficient_memory` / `replacement_in_progress`, `503 model_replace_failed` |
| `POST /admin/models/{id}/unload` | `{"wait", "drain"}` | `200 unloaded`/`not_loaded`, `202 unloading`/`already_unloading` |

`{id}` must match `[a-z0-9][a-z0-9._-]{0,63}`. Models are only ever
resolved through the registry; no endpoint accepts a filesystem path. Both
operations are idempotent.

Additional error codes in worker mode: `503 model_not_loaded` (registered
but not deployed), `503 worker_failed` (worker died during the request).

The `model` field also accepts aliases from `routing.aliases` and version pins
(`forge-tiny@1.0.0`). The response echoes the requested name.

### `POST /v1/chat/completions`

Supported fields: `model`, `messages` (`role` ∈ system/user/assistant, string
`content`), `max_tokens` / `max_completion_tokens`, `temperature` (0 = greedy),
`top_p`, `top_k` (extension), `seed`, `stream`, `stream_options.include_usage`,
`user` (ignored).

Accepted only at their neutral values: `n=1`, `presence_penalty=0`,
`frequency_penalty=0`, `logprobs=false`, `stop` (empty), `tools` (empty),
`response_format={"type":"text"}`. Any other field is rejected.

System messages are folded into the first user turn: the model was never
trained with system prompts.

**Streaming** (`stream: true`) uses Server-Sent Events:

```
data: {"id":"chatcmpl-…","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}],…}
data: {… "delta":{"content":"The"} …}
data: {… "delta":{"content":" sky"} …}
data: {… "delta":{},"finish_reason":"stop"}
data: {… "choices":[],"usage":{…}}        # only with stream_options.include_usage
data: [DONE]
```

Response headers are sent only after the request has been admitted and its
prompt validated, so admission errors keep their proper HTTP status even
when streaming. An error after streaming has started arrives as a final
`data: {"error": {…}}` event with no `[DONE]`. A partially streamed
generation is never retried.

**Cancellation:** if the client disconnects, generation stops at the next
token and the model's concurrency slot is released once the generation
thread has returned.

Example:

```powershell
$env:FORGE_API_KEYS = "dev-key"; python -m apps.gateway
```

```powershell
curl.exe -N http://127.0.0.1:8000/v1/chat/completions -H "Authorization: Bearer dev-key" -H "Content-Type: application/json" -d '{\"model\":\"forge-tiny\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"What color is the sky?\"}]}'
```
