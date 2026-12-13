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
* **Non-streaming disconnect detection** polls every 100 ms; the status code
  recorded for those requests (499) never reaches the client.
* **API subset only**: no `stop` strings, `n>1`, logprobs, tools or
  penalties; system prompts are folded into the first user turn.
* **Edge case:** if a client disconnects between admission and the first
  byte of a streaming response, the generation runs to `max_tokens` or the
  deadline before its slot is released.
