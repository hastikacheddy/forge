# Adding a backend

A backend runs one model inside a worker process. The rest of FORGE (gateway,
scheduler, supervisor) only knows the interface in `backends/base.py`.

**Implemented:** `pytorch` (the trained model) and `fake` (deterministic, with
fault injection, for tests). **Not implemented:** llama.cpp, MLX and vLLM. This page
describes how they would fit. None of it has been tried.

## Interface

| Method | Contract |
|---|---|
| `load(path)` | Load the model from a registered artifact folder and return its details. Raise `ModelLoadError` if it cannot be loaded; the worker is not retried. |
| `unload()` | Release the model. The worker process then exits, which frees everything else. |
| `prepare_chat(messages, max_tokens)` | Apply the chat format and tokenise. Raise `ContextLengthExceeded` if it does not fit. |
| `generate(prompt, params, cancel, outcome)` | Yield tokens one by one. Check `cancel` before each token and stop quickly. Fill in `outcome`. |

All methods block; the worker runs them in threads and keeps answering heartbeats.
With `max_concurrency` above 1, `generate` is called from several threads at once.

A backend gets for free: process isolation, heartbeats, restarts, queueing,
deadlines, retries, streaming, metrics and version switches.

## Steps

1. Implement `InferenceBackend` in `backends/<name>/`.
2. Add it to `make_backend` in `workers/runtime/worker.py`. Import it inside the
   function, so that other workers do not load its libraries.
3. Set `backend: <name>` in `configs/forge.yaml`. `backend_options` are passed to the
   constructor; an unknown option fails the load.
4. Register the model. The registry currently expects the layout of FORGE's own
   models (`model.pt`, `tokenizer.json`, `config.json`, `metadata.json` with
   checksums). Other formats need this made configurable first.

## Planned adapters

| | llama.cpp | MLX | vLLM |
|---|---|---|---|
| Runs on | CPU or GPU | Apple silicon | mainly Linux with NVIDIA GPUs |
| Way in | Python bindings inside the worker, or a local server process owned by it | Python library inside the worker | its engine inside the worker, or a local server |
| `load` | open a GGUF file | load weights and tokenizer | start the engine (can take minutes: raise `startup_timeout_s`) |
| `cancel` | stop taking tokens | stop taking tokens | abort the request in the engine |
| `max_concurrency` | 1, or the number of server slots | 1 | many |
| Main open question | model files are one GGUF file | none of FORGE has run on macOS | two schedulers, see below |

**vLLM has its own scheduler.** It batches running requests continuously. FORGE
would then choose the worker, bound the queue and enforce deadlines, while vLLM
decides what runs together. `max_concurrency` would set how many requests FORGE
hands over at once. FORGE's CPU-based `resource_aware` score would say little about
such a worker; it would need GPU memory reported by the worker.
