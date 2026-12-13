"""Worker state machine and restart policy (pure logic, no I/O)."""

from __future__ import annotations

import time
from collections import deque
from enum import Enum
from typing import Callable

from forge_core.config import RestartPolicyConfig


class WorkerState(str, Enum):
    STARTING = "STARTING"    # process launched, waiting for hello + model load
    READY = "READY"          # loaded, has free capacity
    BUSY = "BUSY"            # loaded, all concurrency slots in use
    DRAINING = "DRAINING"    # no new work; finishing in-flight requests before stopping
    UNHEALTHY = "UNHEALTHY"  # failure detected; process being torn down
    STOPPED = "STOPPED"      # no process


S = WorkerState
ALLOWED: dict[WorkerState, frozenset[WorkerState]] = {
    S.STOPPED: frozenset({S.STARTING}),
    S.STARTING: frozenset({S.READY, S.UNHEALTHY, S.STOPPED}),
    S.READY: frozenset({S.BUSY, S.DRAINING, S.UNHEALTHY, S.STOPPED}),
    S.BUSY: frozenset({S.READY, S.DRAINING, S.UNHEALTHY, S.STOPPED}),
    S.DRAINING: frozenset({S.STOPPED, S.UNHEALTHY}),
    S.UNHEALTHY: frozenset({S.STARTING, S.STOPPED}),
}
SERVING = frozenset({S.READY, S.BUSY})


class InvalidTransition(Exception):
    pass


class StateMachine:
    def __init__(self, initial: WorkerState = S.STOPPED, clock: Callable[[], float] = time.time,
                 on_transition: Callable[[WorkerState, WorkerState, str], None] | None = None) -> None:
        self.state = initial
        self._clock = clock
        self._on_transition = on_transition
        self.history: deque[tuple[float, str, str, str]] = deque(maxlen=50)

    def can(self, to: WorkerState) -> bool:
        return to in ALLOWED[self.state]

    def transition(self, to: WorkerState, reason: str = "") -> None:
        if to not in ALLOWED[self.state]:
            raise InvalidTransition(f"{self.state.value} -> {to.value} is not allowed ({reason})")
        frm, self.state = self.state, to
        self.history.append((self._clock(), frm.value, to.value, reason))
        if self._on_transition is not None:
            self._on_transition(frm, to, reason)


class RestartPolicy:
    """At most ``max_restarts`` restarts per sliding ``window_s``; exponential
    backoff between attempts. Prevents restart loops: once the budget is spent
    the worker stays STOPPED until an operator reloads it."""

    def __init__(self, cfg: RestartPolicyConfig, clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self._clock = clock
        self._failures: deque[float] = deque()

    def _prune(self) -> None:
        cutoff = self._clock() - self.cfg.window_s
        while self._failures and self._failures[0] < cutoff:
            self._failures.popleft()

    def record_failure(self) -> None:
        self._failures.append(self._clock())

    def recent_failures(self) -> int:
        self._prune()
        return len(self._failures)

    def allow_restart(self) -> bool:
        return self.recent_failures() <= self.cfg.max_restarts

    def backoff_s(self) -> float:
        n = max(1, self.recent_failures())
        return min(self.cfg.backoff_max_s, self.cfg.backoff_initial_s * 2 ** (n - 1))

    def reset(self) -> None:
        self._failures.clear()
