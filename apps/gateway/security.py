"""API-key authentication and token-bucket rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass
from typing import Callable, Literal

from forge_core.config import AuthConfig, RateLimitConfig
from forge_core.errors import Forbidden, RateLimited, Unauthorized

Scope = Literal["client", "admin"]


@dataclass(frozen=True)
class Principal:
    key_id: str  # short hash of the key; safe to log, never the key itself
    scopes: frozenset[str]


def key_id(key: str) -> str:
    return "key_" + hashlib.sha256(key.encode()).hexdigest()[:12]


class Authenticator:
    def __init__(self, cfg: AuthConfig) -> None:
        self.enabled = cfg.enabled
        self._client = [k.get_secret_value() for k in cfg.api_keys]
        self._admin = [k.get_secret_value() for k in cfg.admin_api_keys]
        if self.enabled and not (self._client or self._admin):
            raise ValueError("auth is enabled but no API keys are configured "
                             "(set FORGE_API_KEYS / FORGE_ADMIN_API_KEYS or FORGE_AUTH_ENABLED=false)")

    @staticmethod
    def _match(token: str, keys: list[str]) -> bool:
        # compare against every key so timing does not reveal which one matched
        found = False
        for k in keys:
            found |= hmac.compare_digest(token.encode(), k.encode())
        return found

    def authenticate(self, authorization: str | None, required: Scope, client_host: str) -> Principal:
        if not self.enabled:
            return Principal(key_id=f"anon:{client_host}", scopes=frozenset({"client", "admin"}))
        if not authorization or not authorization.lower().startswith("bearer "):
            raise Unauthorized("missing bearer token", code="missing_api_key")
        token = authorization[7:].strip()
        scopes = set()
        if self._match(token, self._admin):
            scopes |= {"admin", "client"}
        elif self._match(token, self._client):
            scopes.add("client")
        else:
            raise Unauthorized("invalid API key")
        if required not in scopes:
            raise Forbidden(f"this endpoint requires the {required!r} scope")
        return Principal(key_id=key_id(token), scopes=frozenset(scopes))


class RateLimiter:
    """Token bucket per principal. ``clock`` is injectable for deterministic tests."""

    def __init__(self, cfg: RateLimitConfig, clock: Callable[[], float] = time.monotonic) -> None:
        self.enabled = cfg.enabled
        self.rate = cfg.requests_per_minute / 60.0
        self.burst = float(cfg.burst)
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_ts)

    def check(self, key: str) -> None:
        if not self.enabled:
            return
        now = self._clock()
        tokens, last = self._buckets.get(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        if tokens < 1.0:
            self._buckets[key] = (tokens, now)
            raise RateLimited("rate limit exceeded", retry_after_s=(1.0 - tokens) / self.rate)
        self._buckets[key] = (tokens - 1.0, now)
        if len(self._buckets) > 10_000:  # bound memory: drop the oldest entries
            for k in sorted(self._buckets, key=lambda k: self._buckets[k][1])[:1_000]:
                del self._buckets[k]
