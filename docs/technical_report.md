# FORGE: technical report

Release 0.1.0, December 2026. This report describes what was built, why, what was
measured and what is missing. Details are in the linked pages.

## 1. Purpose

FORGE runs locally trained language models as a service on one machine. It accepts
requests through an OpenAI-style API, decides which worker process runs each one and
when, streams the answer, and keeps going when a worker fails or the machine is
overloaded.

The model is deliberately small (3.5 million parameters, trained from scratch on
synthetic text). It only exists to give the platform real work. The subject of the
project is everything around the model.

## 2. Architecture

```mermaid
flowchart LR
    C[Clients] -->|HTTP, SSE| G
    A[Operator] -->|admin API| G
    subgraph GP[Gateway process]
        G[API gateway<br/>auth, limits, validation] --> R[Router<br/>which model]
        R --> AD[Admission<br/>is there room]
        AD --> S[Scheduler<br/>which worker, when]
        S --> CP[Control plane<br/>deployments, retries, circuit breaker]
        CP --> SV[Supervisor<br/>start, watch, restart]
        RM[Resource monitor] --> AD
        REG[(Registry<br/>SQLite)] --> CP
    end
    SV <-->|framed JSON<br/>127.0.0.1| W1[Worker 1<br/>backend + model]
    SV <-->|framed JSON<br/>127.0.0.1| W2[Worker N<br/>backend + model]
    G -.->|/metrics| P[Prometheus, Grafana]
```

| Part | Code | Responsibility |
|---|---|---|
| Gateway | `apps/gateway/` | HTTP, keys, rate limits, validation, streaming, disconnects |
| Router | `forge_core/router/` | Turns a name, alias or `model@version` into a deployed model |
| Admission | `forge_core/resource_manager/` | Refuses work when memory, CPU or the number of requests is over a limit |
| Scheduler | `forge_core/scheduler/` | Bounded queue per model, four policies, deadlines |
| Control plane | `forge_core/control_plane/` | Model loading, unloading and switching; retries |
| Circuit breaker | `forge_core/reliability/` | Stops sending work to a model that keeps failing |
| Supervisor | `workers/supervisor/` | Worker processes: start, health, restart, drain, stop |
| Worker | `workers/runtime/` | Loads one model and generates tokens |
| Backend | `backends/` | Connects a model library to the worker |
| Registry | `models/registry/` | Versions, checksums, training details |

### Life of a request

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant P as Control plane
    participant W as Worker
    C->>G: POST /v1/chat/completions
    G->>G: check key, rate limit, body; assign request id
    G->>P: route and admit
    P->>P: wait in the bounded queue
    P->>W: generate (worker chosen by the policy)
    W-->>P: first token
    P-->>G: started (no retry from here on)
    G-->>C: 200 and first token
    loop until finished
        W-->>C: token
    end
    W-->>P: done, slot already free
    G-->>C: [DONE]
    G->>G: metrics and one log line with all timings
```

A request can be refused at each step with its own error code: a bad request (`400`),
a missing key (`401`), an unknown model (`404`), the rate limit (`429`), a full queue or
low memory (`503` with `Retry-After`), or an expired deadline (`504`). Every stage writes
a log line with the request id, in the gateway and in the worker.

### Life of a worker

```mermaid
stateDiagram-v2
    [*] --> STARTING
    STARTING --> READY: model loaded
    READY --> BUSY: all slots taken
    BUSY --> READY: slot freed
    READY --> DRAINING: stop requested
    BUSY --> DRAINING: stop requested
    DRAINING --> STOPPED: requests finished
    STARTING --> UNHEALTHY: timeout or crash
    READY --> UNHEALTHY: crash or silence
    BUSY --> UNHEALTHY: crash or silence
    UNHEALTHY --> STARTING: restart allowed
    UNHEALTHY --> STOPPED: no restarts left
```

This shows the main paths. `workers/supervisor/state.py` holds the full list, and any
other transition raises an error.

## 3. Main decisions and their cost

| Decision | Reason | Cost |
|---|---|---|
| Workers are separate processes | A crash or memory leak in a model cannot take down the gateway, and stopping a worker returns all its memory | About 230 MB and 2.5 s of PyTorch import per worker |
| Workers connect to the gateway over a local socket | Works the same on Windows and Linux, fits `asyncio`, and a lost connection reveals a crash at once | Own message format to maintain; a local token is needed |
| `subprocess` instead of `multiprocessing` | Full control over process groups, environment and logs; no pickling | Start-up and shutdown had to be written by hand |
| Retry only before the first token | A retry starts a new answer. Joining it to a half-sent one would be wrong | Requests that had begun are lost when a worker dies |
| The gateway sends nothing until the first token exists | Retries stay invisible and errors keep their real HTTP status | Waiting clients see no sign of life |
| Every request passes through the queue | One place decides the order, so policies can be swapped while running | A little extra work for requests that could start at once |
| Router and scheduler are separate | Choosing the model and choosing the worker are different questions | One more step |
| Refuse early instead of queueing without limit | Waiting requests time out anyway in an overload (section 5) | Near full load, some requests are refused that would have made it |
| Clients never send paths | The registry resolves ids inside one folder and checks SHA-256 before each load | New models must be registered first |
| Metrics are read from the control plane when scraped | They cannot disagree with the admin API | None noticed |

The scheduling policies are fixed rules, not learned or adaptive ones.

### Changes from the original plan

* **Own load generator instead of Locust**, which times whole responses and not
  single tokens ([details](benchmarking.md)).
* **No Docker files.** Docker was not available for testing
  ([deployment](deployment.md)).
* **No GPU support.** The laptop's driver is too old for current builds.
* **No micro-batching.** The backend runs one sequence at a time, so nothing is
  reported as batching.

## 4. How it was checked

* **Automated tests** cover units and whole-system behaviour. The integration tests
  start real gateway and worker processes, then crash, hang and overload them. A fake
  backend makes the moment of a failure exact; the trained model is used as well.
* **Benchmarks** run the real gateway over HTTP. Each configuration gets the same
  seeded requests, in changing order, over several trials. Client and gateway records
  are joined by request id.
* **The published tables are generated** from raw data in the repository, and a test
  fails if they no longer match.

Running the benchmarks found two bugs that the tests had missed: a client that hung up
while queued still got a worker later, and backend options were silently dropped on
the way to the worker. The second one made a full set of published results wrong. They
were withdrawn and measured again ([details](benchmark_report.md)). Unknown settings
are now errors, and the benchmark checks the length of every answer.

## 5. Measurements

One laptop (6 cores, 15.8 GB RAM, CPU only), one very small model, 16 to 128 output
tokens per request. The [findings](benchmark_report.md) have the details and caveats,
and the [results](benchmarks/results.md) all numbers.

| Topic | Result |
|---|---|
| Overhead | About 0.7 ms of a 33 ms request (16 tokens) is spent in the gateway outside inference |
| First token | 5.3 ms on a free worker; 457 ms with 8 clients on 2 workers, nearly all of it waiting |
| Worker layout | 4 workers × 1 thread: 23.3 requests/s and 946 MB. 1 worker × 6 threads: 8.7 requests/s and 240 MB |
| Scheduling | `least_loaded` had about 20% lower median latency than `fifo` with two slots per worker. No difference was found with one slot or at saturation |
| Overload at 3× capacity | 2.2 answers per second within 2 s without protection, 15.4 with a queue limit |
| Model loading | 2.8 s, nearly all of it importing PyTorch |
| Version switch under load | 6 switches, 1,284 requests, no failures; median latency 30% higher meanwhile |
| Worker killed | Noticed after 78 ms, replaced after 4.5 s, one request lost per kill |

![Overload with and without protection](benchmarks/exp6-overload.png)

## 6. What the measurements say about the design

* **A bounded queue matters most.** It is the simplest of the protections and gives
  nearly all of the benefit under load. Limiting the number of requests in the system
  as well only shortened the wait, because that limit was lower.
* **The memory check is a different kind of protection.** It reacts to other programs
  on the machine, which a queue limit cannot see.
* **`resource_aware` scheduling did not pay off.** It was slower than the simpler
  `least_loaded` in all four trials with two slots. It stays available, but is not the
  default. It might help with unequal workers, which were not tested.
* **Process isolation is affordable for throughput and expensive in memory.** Several
  small processes beat one large one here, at about 230 MB each.
* **Starting a worker is slow because of PyTorch.** A spare worker that has already
  imported it would shorten loading, recovery and version switches. This is the most
  useful next step for availability.
* **Retrying only before the first token is a real trade-off.** In the kill test, all 8
  affected requests had already produced output, so none could be retried.

## 7. Limitations

The full list is in [`LIMITATIONS.md`](LIMITATIONS.md). The most important ones:

* One machine, tested on Windows 11 with Python 3.12 only.
* CPU only, no batching, one real backend.
* No security review; meant for `127.0.0.1`.
* Queues are in memory, so waiting requests are lost when the gateway stops.
* The benchmarks say nothing about large models, GPUs or long-running operation.

## 8. Possible next steps

1. Keep a spare worker with PyTorch already imported.
2. Run the tests on Linux and automatically for each change.
3. Add a llama.cpp backend, which needs the registry to accept other file layouts
   ([design notes](backends.md)).
4. Batching inside the PyTorch backend, measured against the current design.
5. Runs of several hours, to look for leaks and drift.
