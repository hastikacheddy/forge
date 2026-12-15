# Benchmark findings

What six experiments showed about FORGE on one laptop, 15 December 2026. Every
table and chart is in [`benchmarks/results.md`](benchmarks/results.md), which is
generated from the raw data. How the experiments work is in
[`benchmarking.md`](benchmarking.md).

**Setup:** Windows 11, 6 cores / 12 threads, 15.8 GB RAM, CPU only. The model is
`forge-tiny` (about 3.5M parameters), with a mix of 16, 48 and 128 output tokens.
Values are medians over 3 or 4 trials unless stated. They describe this machine
and this very small model, and should not be carried over to large models or GPUs.

FORGE does **not** batch. Each worker slot runs one request at a time, so all
throughput below comes from independent requests running side by side.

## Summary

| Question | Answer |
|---|---|
| Which scheduling policy is best? | With two slots per worker, `least_loaded` had about 20% lower median latency than `fifo`. With one slot, or when saturated, no difference was found. |
| Is `resource_aware` better than `least_loaded`? | No. With two slots it was slightly slower. |
| Many small workers or one large one? | Many small ones: 4 workers × 1 thread gave 23 requests/s, 1 worker × 6 threads gave 8.7. They use four times the memory. |
| What does overload do without protection? | At 1.5× capacity, answers within 2 s drop from 14.5 to 4.1 per second and the queue keeps growing. |
| Is admission control needed on top of the queue limit? | Not for load: the queue limit gives the same number of timely answers. For memory pressure, yes: the queue limit does not react to it. |
| What does a worker crash cost? | The requests that had already produced output. Others are retried. |

## Earlier results were withdrawn

Two earlier sets of runs are not used:

1. The first load generator was too slow and added seconds of its own delay.
2. In the second set, the setting that fixes the output length never reached the
   model. Requests averaged about 13 output tokens instead of 51, so the results
   were described wrongly. They are still in the Git history (commit `18cf90a`)
   and **should not be used**.

Both faults are fixed. Every phase now fails if an answer does not have exactly the
requested length, and unknown settings are rejected at start-up.

## 1. Scheduling policies

Three workers, 1 thread each, 4 trials of 30 s per policy.

**Two slots per worker, 60% load.** Median latency per trial, ms:

| Trial | `fifo` | `least_loaded` | `resource_aware` |
|---|---|---|---|
| 1 | 166 | 141 | 148 |
| 2 | 150 | 121 | 124 |
| 3 | 153 | 120 | 126 |
| 4 | 150 | 122 | 137 |

* `fifo` fills the first worker before using the next (62% / 34% / 11%
  utilisation, against about 31% each), so more requests share a worker and slow
  each other down. `least_loaded` had the lower p50, p95 and p99 in all 4 trials.
  At p99 the gap is small (4–8%).
* `resource_aware` also had a lower median than `fifo`, but was slower than
  `least_loaded` in all 4 trials. The workers are identical and share one machine,
  so there is no resource difference for it to use. Unequal workers were not
  tested.

**One slot per worker, 60% load:** medians of 145–147 ms for all three. A worker is
either free or not, so there is little to choose.

**Saturated:** 20–21 requests/s for all three, with more difference between trials
than between policies.

`least_loaded` remains the default.

**One discarded attempt matters here.** Three attempts were repeated because other
programs used more than 8% of the CPU, a limit set before the run. One was
`least_loaded` in trial 2: at 8.7% its median was 162 ms, slower than `fifo`; the
repeat gave 121 ms. Had it been kept, `least_loaded` would have won 3 of 4 trials.
It also shows how sensitive these latencies are to other programs.

## 2. Concurrency

| Deployment | Requests/s at 8 clients | p99 at 8 clients | Workers' memory |
|---|---|---|---|
| 4 workers × 1 thread | 23.3 | 0.71 s | 946 MB |
| 2 workers × 2 threads | 15.3 | 0.91 s | 476 MB |
| 1 worker × 2 threads | 9.7 | 1.28 s | 239 MB |
| 1 worker × 6 threads | 8.7 | 1.66 s | 240 MB |

* **Six threads are slower than two** for a single worker, in every trial and at
  every number of clients, while using nearly three times the CPU (54% against
  20%). The matrices of this model are too small to be worth splitting up. A larger
  model may behave differently.
* **Throughput stops growing once every slot is busy.** After that, more clients
  only wait longer.
* **The queue limit holds.** With 32 and 64 clients at most 16 requests waited, the
  rest were refused, p99 stayed below 3.2 s in every trial and nothing failed in any
  other way. Refusing up to 95% of attempts had no clear effect on throughput.

## 3. Model lifecycle

* **Loading takes 2.8 s**, of which 2.4 s are spent inside the worker. Nearly all of
  that is importing PyTorch: measured separately, the import takes about 2.5 s and
  reading the weights 0.015 s. Keeping a started worker ready would help far more
  than faster checkpoint loading.
* **Unloading takes 0.34 s.** The worker process was gone every time. The host's free
  memory rose by 187 MB, about what loading had taken (189 MB).
* **Switching versions under load:** 6 switches, 1,284 requests, no failures. The new
  version was serving after 5.1 s. During a switch, median latency rose from 214 to
  278 ms and worker memory peaked at 932 MB, about double.

## 4. Failure recovery

* **Killed workers** (8 kills under load): detected after 78 ms (at most 212 ms),
  serving again after 4.5 s. Each kill cost one request, which had already produced
  output and failed with `worker_failed`. The other 1,182 requests succeeded.
* **Retry rule:** crashes and hangs before the first token were always retried and
  succeeded (10 of 10). After the first token the client always got an error and
  never a second attempt (10 of 10).
* **Hangs** cost the client the full stall timeout (2 s in this test).
* **Bad input stays away from workers.** A damaged checkpoint was refused in about
  5 ms (once 45 ms) without starting a worker, and malformed requests in about 5 ms
  without reaching one.
* **Client cancellation** freed the slot in about 19 ms, or the queue place in about
  16 ms.

This experiment **found a bug** during development: a client that hung up while
queued kept its place and later occupied a worker. It is fixed and has a regression
test.

Token-level faults, load failures and bursts used the fake backend, where the moment
of failure can be controlled. Kills and damaged checkpoints used the real model.

**About the CPU warnings** for Experiments 3 and 4 in the results: workers started
during the measurement are counted as "other programs", and both experiments start
workers constantly. The 43% and 17% are therefore upper limits. In the half-second
samples, the CPU use not explained by running workers had a median of 7% and 5%,
which still includes workers starting up. These two experiments are not repeated
automatically, so some interference cannot be ruled out.

## 5. Streaming

* **First token after 5.3 ms** for a short prompt on a free worker and 9.7 ms for a
  long one. Then about 2 ms per token.
* **Waiting dominates under load.** With 8 clients on 2 workers the first token took
  457 ms, while the gap between tokens only rose from 2.0 to 2.3 ms.
* **Streaming costs nothing measurable:** 134 ms in total against 132 ms without it,
  within the spread. The first output came after 5.5 ms instead of 132 ms.
* **Disconnects** stopped generation after 6 tokens in all 40 cases (the client left
  after 5 of 200). The slot was free 3.4 ms later.
* **Creating an `httpx` client for every request adds about 306 ms** outside the
  gateway. Reusing one adds about 5 ms. This explains the slow client seen in early
  tests.

## 6. Admission control

Two workers, requests arriving at random at a fixed rate, 10 s deadline. Measured
capacity: 14.9 requests/s.

| Load 3× capacity | Succeeded | Refused | Timed out | Within 2 s, per s | Median | Longest queue |
|---|---|---|---|---|---|---|
| No protection | 39% | 0% | 61% | 2.2 | 7.7 s | 481 |
| Queue limit 16 | 35% | 65% | 0% | 15.4 | 1.2 s | 16 |
| Admission control, 12 in flight | 34% | 66% | 0% | 15.3 | 0.76 s | 10 |

* **Protection does not create capacity.** About the same number of requests succeed
  either way. The difference is that they finish in time, and that the others learn
  at once that they were refused.
* **Admission control is faster here only because its limit is lower:** 12 requests
  in the system instead of 18. A shorter queue limit should do the same; that was not
  tested.
* **Near capacity, protection costs a little.** At 1× load, admission control refused
  6% of requests and the queue limit 1%. Without limits, all succeeded.
* **Overload without protection gets worse with time.** Each trial lasted 20 s and the
  unprotected queue was still growing, so a longer overload would look worse.
* **Memory:** when another program took memory until less than the configured floor was
  free, FORGE refused 108 of 115 requests (`resource_exhausted`) and recovered when the
  memory came back. Without admission control it kept serving. Memory never actually
  ran out in this test, so it shows that the mechanism works, not that it prevented a
  failure.

## What these results do not show

* One laptop, one tiny model, CPU only, gateway and clients on the same machine.
* Short trials (10–30 s). Slow effects such as leaks or fragmentation would not appear.
* Three or four trials show the spread but are too few for strong statistical claims.
  Small differences should be read as "none found".
* Trials differ from each other, partly because each has its own random requests. In
  Experiment 2, requests/s of the same configuration varied by up to 32% between
  trials and tokens/s by up to 13%. Compare configurations within a trial, and do not
  compare experiments with each other.
* The load is synthetic, with fixed output lengths.
