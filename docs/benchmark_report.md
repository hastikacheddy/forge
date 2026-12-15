# Benchmark findings (Milestone 7)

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
| Which scheduling policy is best? | With one slot per worker, or when saturated: no measurable difference. With two slots, `least_loaded` had about 6% lower median latency than `fifo`, but no better p95 or p99. |
| Is `resource_aware` better than `least_loaded`? | No benefit was found. |
| Many small workers or one large one? | Many small ones: 4 workers × 1 thread gave 81 requests/s, 1 worker × 6 threads gave 29. They use four times the memory. |
| What does overload do without protection? | At 1.5× capacity, answers within 2 s drop from 55 to 21 per second and the queue keeps growing. |
| Is admission control needed on top of the queue limit? | Not for load: the queue limit gives nearly all of the benefit. For memory pressure, yes: the queue limit does not react to it. |
| What does a worker crash cost? | The one request it was running, if that had already produced output. Otherwise it is retried. |

## 1. Scheduling policies

Three workers, 1 thread each, 4 trials of 20 s per policy.

* **One slot per worker, 60% load:** median latency was 46–47 ms and p99
  111–113 ms for all three policies. Differences are smaller than the spread
  between trials. This is expected: a worker is either free or not, so there is
  little to choose.
* **Two slots per worker, 60% load:** `fifo` fills the first worker before using
  the next (67% / 49% / 28% utilisation, against about 46% each), so more
  requests share a worker. Median latency was 64.4 ms with `fifo`
  and 60.6 ms with `least_loaded`. `least_loaded` was lower in all 4 trials, and
  in all 4 trials of the earlier run described below. The tail does not follow:
  in 3 of 4 trials `fifo` had the *lower* p95.
* **Saturated:** 70 requests/s for all three.
* **`resource_aware`** was never measurably better than `least_loaded`. All
  workers here are identical and share one machine, so there is no resource
  difference for it to use. Unequal workers were not tested.

`least_loaded` remains the default. The evidence for it is modest.

**This experiment was run twice.** During the first run another program used the
CPU (host CPU 28–52% in some trials, 19–23% in comparable ones), which slowed
some policies more than others. The second run was accepted because host CPU was
level across policies (14–18%, 24–27% and 30–32% in the three scenarios), not
because of its result. Both are saved; the first is
`20261215T113501Z-exp1_scheduling`.

## 2. Concurrency

| Deployment | Requests/s at 8 clients | p99 at 8 clients | Workers' memory |
|---|---|---|---|
| 4 workers × 1 thread | 81 | 152 ms | 946 MB |
| 2 workers × 2 threads | 53 | 209 ms | 478 MB |
| 1 worker × 2 threads | 34 | 311 ms | 240 MB |
| 1 worker × 6 threads | 29 | 348 ms | 241 MB |

* **Six threads are slower than two** for a single worker, while using nearly
  three times the CPU (53% against 19%). The matrices of this model are too small
  to be worth splitting up. A larger model may behave differently.
* **Throughput stops growing once every slot is busy.** After that, more clients
  only wait longer.
* **The queue limit holds.** With 32 and 64 clients at most 16 requests waited,
  the rest were refused, p99 stayed below 0.9 s in every trial and nothing
  failed in any other way. Throughput fell by 6–11% at 64 clients (compared with 8). The likely
  cause is the cost of refusing hundreds of requests per second, but this was
  not isolated.

## 3. Model lifecycle

* **Loading takes 2.8 s**, of which 2.35 s are spent inside the worker. Nearly
  all of that is importing PyTorch: measured separately, the import takes about
  2.5 s and reading the weights 0.015 s. Keeping a started worker ready would
  help far more than faster checkpoint loading.
* **Unloading takes 0.34 s.** The worker process was gone every time. The host's
  free memory rose by 187 MB, about what loading had taken (186 MB).
* **Switching versions under load:** 6 switches, 4,502 requests, no failures.
  The new version was serving after 4.9 s. While both versions were in memory,
  median latency rose from 69 to 92 ms and worker memory doubled to 941 MB.

## 4. Failure recovery

* **Killed workers** (8 kills under load): detected after 54 ms (at most
  210 ms), serving again after 4.3 s. Each kill hit one running request. Six had
  already produced output and failed with `worker_failed`; two had not and were
  retried successfully. The other 4,167 requests were unaffected.
* **Retry rule:** crashes and hangs before the first token were always retried
  and succeeded (10 of 10). After the first token the client always got an error
  and never a second attempt (10 of 10).
* **Hangs** cost the client the full stall timeout (2 s in this test).
* **Bad input stays away from workers.** A damaged checkpoint was refused in
  about 5 ms without starting a worker, and malformed requests in about 5 ms
  without reaching one.
* **Client cancellation** freed the slot in about 19 ms, or the queue place in
  about 16 ms.

This experiment **found a bug**: a client that hung up while queued kept its
place and later occupied a worker. It is fixed and has a regression test.

Token-level faults, load failures and bursts used the fake backend, where the
moment of failure can be controlled. Kills and damaged checkpoints used the real
model.

## 5. Streaming

* **First token after 5.6 ms** for a short prompt on a free worker and 10.3 ms for
  a long one (112 tokens). Then about 2 ms per token.
* **Waiting dominates under load.** With 8 clients on 2 workers the first token
  took 118 ms, while the gap between tokens stayed near 2.4 ms.
* **Streaming costs nothing measurable:** 24.1 ms in total against 23.9 ms
  without it, with the first output 4 times sooner.
* **Disconnects** stopped generation after 6 tokens in all 40 cases (the client
  left after 5 of 200). The slot was free 3.6 ms later.
* **The slow client of Milestones 2 and 4 is explained.** Creating an `httpx`
  client for every request adds about 313 ms outside the gateway. Reusing one
  adds about 5 ms.

## 6. Admission control

Two workers, requests arriving at random at a fixed rate, 10 s deadline.

| Load 3× capacity | Succeeded | Refused | Timed out | Within 2 s, per s | Median | Longest queue |
|---|---|---|---|---|---|---|
| No protection | 32% | 0% | 68% | 8.9 | 5.9 s | 1,670 |
| Queue limit 16 | 30% | 70% | 0% | 51 | 0.35 s | 16 |
| Admission control, 12 in flight | 31% | 69% | 0% | 51 | 0.23 s | 10 |

* **Protection does not create capacity.** About the same number of requests
  succeed either way. The difference is that they finish in time, and that the
  others learn at once that they were refused.
* **Admission control is faster here only because its limit is lower:** 12
  requests in the system instead of 18. A shorter queue limit should do the
  same; that was not tested.
* **Near capacity, protection costs a little.** At 1× load it refused 5–7% of
  requests that an unlimited queue would have served, slower but within 2 s.
* **Overload without protection gets worse with time.** Each trial lasted 15 s.
  The unprotected queue was still growing, so a longer overload would look worse.
* **Memory:** when another program took memory until less than the configured
  floor was free, FORGE refused 104 of 158 requests (`resource_exhausted`) and
  recovered when the memory came back. Without admission control it kept
  serving. Memory never actually ran out in this test, so it shows that the
  mechanism works, not that it prevented a failure.

## What these results do not show

* One laptop, one tiny model, CPU only, gateway and clients on the same machine.
* Short trials (10–20 s). Slow effects such as leaks or fragmentation would not
  appear.
* Three or four trials show the spread but are too few for strong statistical
  claims. Small differences should be read as "none found".
* The laptop's speed changes between runs: saturated throughput in Experiment 1
  was 75–80 requests/s in the first run and 69–73 in the second. Compare numbers
  within an experiment, not between experiments.
* The load is synthetic, with fixed output lengths.
