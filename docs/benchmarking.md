# Running the benchmarks

Findings: [`benchmark_report.md`](benchmark_report.md). All numbers, generated
from raw data: [`benchmarks/results.md`](benchmarks/results.md).

## Commands

```powershell
pip install -e ".[dev,bench]"
```

```powershell
python -m apps.benchmark run
```

```powershell
python -m apps.benchmark report
```

`run` takes about two hours on the reference laptop; `run exp1 exp5` runs only
those two. It needs the trained model in `models/checkpoints/forge-tiny/1.0.0`.
`--profile smoke` checks in a few minutes that everything works. It uses a fake
model, so its numbers mean nothing, and `report` ignores it.

Keep the machine plugged in, awake (a closed lid puts it to sleep) and otherwise idle.
Trials wait while other programs are busy, so a busy machine makes the run longer.

## Design

* **The real system is measured.** Each configuration gets its own gateway
  process, worker processes, registry and settings, and is reached over HTTP.
  Rate limiting is off, because the load generator is a single client.
* **Same work for every configuration.** Prompts, output lengths and arrival
  times come from a seed. Configurations compared with each other receive the
  same requests in each trial, and the order of configurations changes between
  trials.
* **Fixed output length.** The model normally stops after 7–23 tokens. The
  backend option `ignore_stop_tokens` makes `max_tokens` exact: 16 (40%),
  48 (40%) or 128 (20%) tokens. Every load phase checks this and fails otherwise.
* **Two kinds of load.** *Closed loop*: N clients, each sending its next
  request when the last one ends. *Open loop*: requests arrive at random times
  at a fixed average rate, whether or not earlier ones have finished. Open-loop
  latency counts from the scheduled time, so a slow system cannot hide delay by
  slowing the generator down.
* **Client and server records are joined** by request id. Queue wait and
  inference time come from the gateway's log, latency from the client.
* **Latency covers successful requests only**, and is always shown next to the
  success rate. Throughput counts requests that finished inside the window.
* **Limits.** A run stops if the host has less than `memory_floor_mb` of free
  memory. The memory test checks first that enough is free.

## Is the load generator in the way?

It was, at first. The first version used `httpx`. At 64 concurrent streams it
used a whole CPU core and added up to 6.5 s (p99) of its own delay, while the
gateway's log showed the same requests finishing in a fraction of a second.
Those results were discarded.

`benchmarks/harness/http_client.py` replaces it: a small HTTP client on asyncio
streams. In the same test it added at most 13 ms (p95). Every measurement now
records the time not accounted for by the gateway. If its p95 exceeds both 20 ms
and 10% of the p95 latency, the run prints a warning and the report repeats it.

**Why not Locust?** The experiments need the arrival time of each streamed
token, an exact arrival schedule, and a join with the server's record of each
request. All three would have to be written on top of Locust anyway.

## Is something else using the machine?

Every load phase compares the CPU time of the whole machine with that of the
benchmark, the gateway and the workers. The rest belongs to other programs.

* **Before a trial**, the run waits until other programs use at most 4% of the CPU.
* **After a trial**, it is repeated if they used more than 8%. The decision looks
  only at CPU time, never at the result. Discarded attempts stay in the raw data
  (`discarded`) and are counted in the report.
* **Experiments 3, 4 and the memory test of 6** kill workers, switch versions or take
  memory, so they are not repeated, only marked. Workers started during a phase
  count as other programs there, which makes the value too high.
* **If the computer sleeps**, the experiment fails and the next one starts.

The limits are in `benchmarks/profiles/full.yaml`. Other programs can still disturb
memory bandwidth, caches and clock speed without using much CPU.

## Saved data

Each experiment writes one directory, `benchmarks/results/<time>-<experiment>/`:

| File | Content |
|---|---|
| `metadata.json` | commit, profile and seed, machine, package versions, every gateway configuration, notes |
| `requests.jsonl.gz` | one line per request: timings from client and gateway, outcome, error code |
| `samples.jsonl.gz` | queue length, memory and CPU twice a second |
| `events.jsonl.gz` | kills, swaps, loads and similar |
| `summary.json` | statistics calculated from the above |

User names, host names, local paths and keys are not recorded.

## Commit ids

The published runs record commit `b494cb7`. In this repository that commit is `1fee09b`:
commit messages were edited before publication, which changes the ids. The files in
the two commits are identical.

## Reproducibility

The same commit, profile and seed give the same requests in the same order.
Timings are not repeatable to the millisecond: they depend on the machine, its
temperature and what else is running. That is why configurations are repeated
and ranges are shown.

The test suite runs all six experiments with the smoke profile and checks that
`benchmarks/results.md` matches the saved data.
