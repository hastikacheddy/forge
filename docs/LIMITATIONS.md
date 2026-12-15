# Known limitations

What FORGE does not do, or has not been shown to do, at release 0.1.0.

## Scope

* **One machine.** Workers connect over the local network interface only. There is
  no clustering and no shared state between gateways.
* **Tested on one laptop** (Windows 11, Python 3.12, CPU). Not run on Linux or
  macOS, with Docker, or with other Python versions.
* **CPU inference only.** The laptop's GTX 1650 Ti was not used. GPU figures
  from `nvidia-smi` are reported, but nothing is decided from them.
* **No batching.** Each worker slot generates one answer at a time.
* **One real backend** (PyTorch, FORGE's own model format). llama.cpp, MLX and vLLM
  are [described](backends.md), not implemented.
* **No security review.** Meant for `127.0.0.1`. `/metrics`, `/health` and `/ready`
  need no key. Worker tokens keep out other local programs, but not an attacker who
  runs as the same user.

## Model

* **The model is a workload, not a product.** It has 3.5 million parameters, was
  trained on synthetic text and cannot answer anything outside its templates.
* **Small vocabulary.** Every word of the corpus became one token at 916 entries,
  below the configured limit of 1,024. Other words are handled poorly.
* **Training is not bit-for-bit reproducible** across machines or thread counts. The
  corpus and the tokenizer are.

## API

* **A subset of the OpenAI interface.** No `stop` strings, `n > 1`, log
  probabilities, tools or penalties. Such requests are refused, not ignored. System
  prompts are merged into the first user message.
* **A queued streaming request receives nothing until it starts**, so a client's read
  timeout has to cover the time in the queue.
* **Rate limits** are kept in memory, per gateway and key.

## Scheduling and admission

* **No preemption.** Priority orders the queue; a running request keeps its slot.
* **Waiting requests are lost when the gateway stops.** Queues are in memory.
* **`Retry-After` is an estimate** based on a moving average of service times, which
  short and long answers share.
* **`resource_aware` uses values up to one heartbeat old** (1 s). It showed no benefit
  over `least_loaded` with identical workers; unequal workers were not tested.
* **Limits apply to the whole machine.** Other programs count towards the CPU and
  memory thresholds. This is intended, but it can refuse requests for reasons outside
  FORGE.
* **The memory check before loading a model is an estimate.** If it refuses a model at
  start-up, the load is not tried again automatically.
* **One version per model** can be active. There is no canary release.

## Reliability

* **No retry after the first token**, not even for non-streaming requests, whose
  client has received nothing yet.
* **A retry goes to the back of the queue** and can be refused there. There is no
  overall limit on retries apart from the circuit breaker.
* **The stall timeout is one value for all models.**
* **A stuck request costs its whole worker**, including other requests running there
  when `max_concurrency` is above 1.
* **The circuit breaker counts consecutive failures**, so a model that fails every
  second request never opens it. Its state is lost on restart.
* **A version switch needs memory and worker slots for both versions** and is not
  written to `forge.yaml`. Old requests that outlast `drain_timeout_s` fail.
* **A `cancel` sent during a worker's shutdown** takes effect only after the grace
  period.
* **In-process mode** (`execution.mode: in_process`) has no process isolation,
  scheduling policies, retries or admin functions. A crash in a backend stops the
  gateway.
* **Stalled workers and the circuit breaker were tested with the fake backend only.**

## Observability

* **Alert thresholds are not tuned**, and no Alertmanager is configured, so nobody is
  notified. False-alarm rates are unknown. The low-memory alert was only tested in
  `promtool`.
* **Prometheus and Grafana are not part of the test suite.** The tests check files and
  metric names.
* **Worker memory and CPU are up to one heartbeat old.**
* **Percentiles from histograms are estimates**, because buckets are fixed.
* **Logs are not rotated or collected**, and there is no distributed tracing.

## Benchmarks

* **One machine, one tiny model.** Clients, gateway and workers share the same cores.
  Results should not be carried over to large models or GPUs.
* **Short trials, few repetitions.** Leaks and slow drift would not show, and small
  differences cannot be established.
* **Other programs can still interfere.** Their CPU use is measured and disturbed trials
  are repeated, but not in the lifecycle, failure and memory tests. Effects on memory
  bandwidth or clock speed are not detected.
* **The memory test stays well above real exhaustion.** It shows that requests are
  refused below the limit, not that a crash was prevented.
* **Some failure tests use the fake backend**, as marked in the report.

## Tests

* Integration tests start real processes and depend on real time. They need a machine
  that can start a Python process within a few seconds.
* There is no static type checking or linting in the test suite.
