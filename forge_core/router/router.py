"""Model router: decides *which model deployment* serves a request.

Worker selection is not done here; that is the scheduler's job. The router
is a fixed, ordered list of deterministic rules, documented below and in
``docs/scheduling.md``. There is no learned or heuristic routing.

Rules, applied in order:

1. Parse ``model`` as ``<name>`` or ``<name>@<version>``; both parts must be
   valid identifiers.                                    -> 400 invalid_request
2. Resolve aliases (``routing.aliases``), one level only.
3. The name must be deployed.                             -> 503 model_not_loaded if registered,
                                                             404 model_not_found otherwise
4. A pinned version must equal the deployed version.     -> 404 model_version_not_deployed
5. The deployment must not be unloading and must have at least one live
   worker (serving or (re)starting).                     -> 503 model_unavailable
6. ``max_tokens`` must be below the model's context length (cheap pre-check;
   the exact prompt-length check happens in the worker). -> 400 context_length_exceeded

A deployment that is still starting is routable: the request waits in the
scheduler queue (bounded by its deadline) until a worker is ready.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from forge_core.errors import InvalidRequest, NotFound, ServiceUnavailable

_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


class RoutableDeployment(Protocol):
    model_id: str
    version: str
    unloading: bool
    record: Any

    def live(self) -> bool: ...

    def serving(self) -> bool: ...


@dataclass(frozen=True)
class Route:
    model_id: str
    version: str
    deployment: Any
    rule: str  # "exact" | "alias" | "pinned" | "alias+pinned"


class ModelRouter:
    def __init__(self, deployments: Callable[[], dict[str, RoutableDeployment]],
                 is_registered: Callable[[str], bool], aliases: dict[str, str] | None = None) -> None:
        self._deployments = deployments
        self._is_registered = is_registered
        self.aliases = dict(aliases or {})
        for a, target in self.aliases.items():
            if not _ID.match(a) or not _ID.match(target):
                raise ValueError(f"invalid alias {a!r} -> {target!r}")

    def route(self, model: str, max_tokens: int) -> Route:
        name, sep, pinned = model.partition("@")
        if not _ID.match(name) or (sep and not _ID.match(pinned)) or model.count("@") > 1:
            raise InvalidRequest(f"invalid model identifier {model!r}")
        rule = "exact"
        if name in self.aliases:
            name, rule = self.aliases[name], "alias"
        dep = self._deployments().get(name)
        if dep is None:
            if self._is_registered(name):
                raise ServiceUnavailable(f"model {name!r} is registered but not loaded", code="model_not_loaded")
            raise NotFound(f"model {model!r} does not exist", code="model_not_found")
        if pinned:
            if pinned != dep.version:
                raise NotFound(f"model {name!r} version {pinned!r} is not deployed (deployed: {dep.version})",
                               code="model_version_not_deployed")
            rule = "pinned" if rule == "exact" else "alias+pinned"
        if dep.unloading or not dep.live():
            raise ServiceUnavailable(f"model {name!r} has no live workers", code="model_unavailable")
        ctx = int(dep.record.context_length)
        if max_tokens >= ctx:
            raise InvalidRequest(f"max_tokens={max_tokens} must be below the model context length {ctx}",
                                 code="context_length_exceeded")
        return Route(name, dep.version, dep, rule)
