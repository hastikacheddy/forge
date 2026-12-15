"""Deterministic fake backend for orchestration tests and failure injection.

It emits " t0", " t1", ... with a configurable per-token delay and never
imports torch, so worker processes that use it start in well under a second.

Fault triggers (only when the backend is configured with them):
  * a user message containing ``__fail__``  -> raises an inference error
  * a user message containing ``__crash__`` -> hard process exit after
    ``crash_after_tokens`` tokens; honoured only when ``allow_process_faults``
    is true, which the worker runtime sets, so in-process use can never kill
    the host process.
  * a user message containing ``__hang__`` -> after ``crash_after_tokens``
    tokens the generation stops producing output and *ignores cancellation*
    for ``hang_s`` seconds (a stuck worker that still sends heartbeats).
    Also only with ``allow_process_faults``.
  * ``fault_once_dir``: if set, each fault kind fires only once across all
    worker processes (the first one to create ``<dir>/<kind>.once`` wins);
    later requests with the trigger run normally. Used to test retries.
    The directory comes from the server configuration, never from a request.
Load faults: ``fail_load`` (load error), ``load_delay`` (slow start).
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Iterator, Sequence

from backends.base import (
    BackendError,
    BackendModelInfo,
    ContextLengthExceeded,
    GenerationOutcome,
    GenerationParams,
    InferenceBackend,
    Message,
    ModelLoadError,
    PreparedPrompt,
    TokenOutput,
)


class FakeBackend(InferenceBackend):
    name = "fake"

    def __init__(self, n_tokens: int = 5, delay: float = 0.0, fail_load: bool = False, ctx: int = 64,
                 load_delay: float = 0.0, crash_after_tokens: int = 2, crash_on_load: bool = False,
                 allow_process_faults: bool = False, hang_s: float = 3600.0,
                 fault_once_dir: str | None = None, fail_load_version: str | None = None) -> None:
        self.fail_load_version = fail_load_version  # load error only for this artifact version
        self.n_tokens, self.delay, self.fail_load, self.ctx = n_tokens, delay, fail_load, ctx
        self.load_delay, self.crash_after_tokens = load_delay, crash_after_tokens
        self.crash_on_load = crash_on_load
        self.allow_process_faults = allow_process_faults
        self.hang_s = hang_s
        self.fault_once_dir = Path(fault_once_dir) if fault_once_dir else None
        self._info: BackendModelInfo | None = None
        # instrumentation (read by in-process tests)
        self.cancelled = threading.Event()
        self.completed = 0
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()
        self._fault: dict[tuple[int, ...], str] = {}

    def load(self, artifact_path: Path) -> BackendModelInfo:
        if self.load_delay:
            time.sleep(self.load_delay)
        if self.crash_on_load and self.allow_process_faults:
            os._exit(19)
        if self.fail_load or (self.fail_load_version is not None and artifact_path.name == self.fail_load_version):
            raise ModelLoadError("injected load failure")
        self._info = BackendModelInfo("fake", "1.0.0", "fake", 0, self.ctx, 0, {"backend": "fake"})
        return self._info

    def unload(self) -> None:
        self._info = None

    @property
    def info(self) -> BackendModelInfo | None:
        return self._info

    def prepare_chat(self, messages: Sequence[Message], max_tokens: int) -> PreparedPrompt:
        if self._info is None:
            raise ModelLoadError("no model loaded")
        n = sum(len(m.content.split()) for m in messages) + 2
        if n + max_tokens > self.ctx:
            raise ContextLengthExceeded(f"prompt is {n} tokens; {n} + {max_tokens} exceeds context {self.ctx}")
        text = " ".join(m.content for m in messages if m.role == "user")
        ids = tuple(range(n))
        for kind in ("crash", "hang", "fail"):
            if f"__{kind}__" in text:
                if self._claim(kind):
                    self._fault[ids] = kind
                break
        return PreparedPrompt(ids, n)

    def _claim(self, kind: str) -> bool:
        """With ``fault_once_dir``, only the first claim of each fault kind (across processes) succeeds."""
        if self.fault_once_dir is None:
            return True
        try:
            fd = os.open(self.fault_once_dir / f"{kind}.once", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.close(fd)
        return True

    def generate(self, prompt: PreparedPrompt, params: GenerationParams, cancel: threading.Event,
                 outcome: GenerationOutcome) -> Iterator[TokenOutput]:
        fault = self._fault.pop(prompt.token_ids, None)
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if fault == "fail":
                raise BackendError("injected inference failure")
            limit = min(self.n_tokens, params.max_tokens)
            for i in range(limit):
                if cancel.is_set():
                    self.cancelled.set()
                    outcome.finish_reason, outcome.completion_tokens = "cancelled", i
                    return
                if fault == "crash" and self.allow_process_faults and i >= self.crash_after_tokens:
                    os._exit(17)
                if fault == "hang" and self.allow_process_faults and i >= self.crash_after_tokens:
                    time.sleep(self.hang_s)  # deliberately deaf to ``cancel``
                if self.delay:
                    time.sleep(self.delay)
                yield TokenOutput(i, f" t{i}")
            outcome.finish_reason = "length" if limit == params.max_tokens else "stop"
            outcome.completion_tokens = limit
            self.completed += 1
        finally:
            with self._lock:
                self.active -= 1
