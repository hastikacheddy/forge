"""Per-model circuit breaker.

Counts only *infrastructure* failures (worker crashed, stalled, unreachable,
or an internal inference error), never client errors, client cancellations
or deadlines the client chose. When ``failure_threshold`` such failures
happen in a row the circuit opens and requests are rejected immediately
(``503 circuit_open`` with ``Retry-After``) instead of being queued behind a
model that is failing. After ``open_s`` the circuit is half-open: up to
``half_open_max`` probe requests are let through; a success closes the
circuit, a failure re-opens it for another ``open_s``.

    CLOSED --threshold consecutive failures--> OPEN --open_s elapsed--> HALF_OPEN
      ^                                         ^                          |
      +---------------- probe succeeded --------+---- probe failed --------+
"""

from __future__ import annotations

import logging
import math
import time
from enum import Enum
from typing import Any, Callable

from forge_core.config import CircuitBreakerConfig
from forge_core.errors import ServiceUnavailable

log = logging.getLogger("forge.reliability")


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpen(ServiceUnavailable):
    pass


class CircuitBreaker:
    def __init__(self, name: str, cfg: CircuitBreakerConfig, clock: Callable[[], float] = time.monotonic) -> None:
        self.name, self.cfg, self._clock = name, cfg, clock
        self.state = CircuitState.CLOSED
        self.consecutive_failures = 0
        self.opened_at: float | None = None
        self.probes_in_flight = 0
        self.opened_total = 0
        self.rejected_total = 0
        self.last_failure: str | None = None

    # ------------------------------------------------------------------ gate
    def before_request(self) -> bool:
        """Admit or reject a request. Returns True if the request is a half-open probe.

        Every admitted request must later call exactly one of ``on_success``,
        ``on_failure`` or ``on_neutral`` with the returned probe flag.
        """
        if not self.cfg.enabled:
            return False
        if self.state == CircuitState.OPEN:
            remaining = self.cfg.open_s - (self._clock() - (self.opened_at or 0.0))
            if remaining > 0:
                self._reject(remaining)
            self._set(CircuitState.HALF_OPEN, "open period elapsed")
        if self.state == CircuitState.HALF_OPEN:
            if self.probes_in_flight >= self.cfg.half_open_max:
                self._reject(1.0)
            self.probes_in_flight += 1
            return True
        return False

    def _reject(self, retry_after: float) -> None:
        self.rejected_total += 1
        raise CircuitOpen(f"model {self.name!r} is failing repeatedly (circuit open; last error: "
                          f"{self.last_failure}); retry later", code="circuit_open",
                          retry_after_s=float(max(1, math.ceil(retry_after))))

    # ------------------------------------------------------------------ outcomes
    def on_success(self, probe: bool) -> None:
        if not self.cfg.enabled:
            return
        self._end_probe(probe)
        self.consecutive_failures = 0
        if self.state != CircuitState.CLOSED and (probe or self.state == CircuitState.HALF_OPEN):
            self._set(CircuitState.CLOSED, "probe succeeded")

    def on_failure(self, probe: bool, reason: str) -> None:
        if not self.cfg.enabled:
            return
        self._end_probe(probe)
        self.last_failure = reason
        self.consecutive_failures += 1
        if self.state == CircuitState.HALF_OPEN or (
                self.state == CircuitState.CLOSED and self.consecutive_failures >= self.cfg.failure_threshold):
            self._open(reason)

    def on_neutral(self, probe: bool) -> None:
        """The request ended in a way that says nothing about model health."""
        self._end_probe(probe)

    def _end_probe(self, probe: bool) -> None:
        if probe and self.probes_in_flight > 0:
            self.probes_in_flight -= 1

    def _open(self, reason: str) -> None:
        self.opened_at = self._clock()
        self.opened_total += 1
        self._set(CircuitState.OPEN, reason)

    def _set(self, state: CircuitState, reason: str) -> None:
        if state != self.state:
            log.warning("circuit state change", extra={"model": self.name, "from": self.state.value,
                                                       "to": state.value, "reason": reason})
            self.state = state

    def reset(self) -> None:
        self.state, self.consecutive_failures, self.opened_at, self.probes_in_flight = CircuitState.CLOSED, 0, None, 0

    # ------------------------------------------------------------------ inspection
    def snapshot(self) -> dict[str, Any]:
        st = self.state
        if st == CircuitState.OPEN and self.opened_at is not None and self._clock() - self.opened_at >= self.cfg.open_s:
            st = CircuitState.HALF_OPEN  # would admit a probe now
        return {"state": st.value, "consecutive_failures": self.consecutive_failures,
                "opened_total": self.opened_total, "rejected_total": self.rejected_total,
                "last_failure": self.last_failure}
