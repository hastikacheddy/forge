from pathlib import Path

import pytest
from pydantic import SecretStr

from apps.gateway.security import Authenticator, RateLimiter
from forge_core.config import AuthConfig, RateLimitConfig, load_config
from forge_core.errors import Forbidden, RateLimited, Unauthorized


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_token_bucket_refills_deterministically() -> None:
    clock = FakeClock()
    rl = RateLimiter(RateLimitConfig(requests_per_minute=60, burst=2), clock=clock)
    rl.check("a")
    rl.check("a")
    with pytest.raises(RateLimited) as e:
        rl.check("a")
    assert e.value.retry_after_s == pytest.approx(1.0)
    rl.check("b")  # independent bucket
    clock.t = 1.0
    rl.check("a")  # one token refilled after 1 s at 1 req/s


def test_authenticator_scopes() -> None:
    a = Authenticator(AuthConfig(api_keys=[SecretStr("c")], admin_api_keys=[SecretStr("adm")]))
    assert a.authenticate("Bearer c", "client", "h").scopes == {"client"}
    assert a.authenticate("Bearer adm", "admin", "h").scopes == {"client", "admin"}
    with pytest.raises(Forbidden):
        a.authenticate("Bearer c", "admin", "h")
    with pytest.raises(Unauthorized):
        a.authenticate("Basic c", "client", "h")
    secret = "super-secret-client-key"
    b = Authenticator(AuthConfig(api_keys=[SecretStr(secret)]))
    p = b.authenticate(f"Bearer {secret}", "client", "h")
    assert secret not in p.key_id and p.key_id.startswith("key_")


def test_auth_enabled_without_keys_refuses_to_start() -> None:
    with pytest.raises(ValueError):
        Authenticator(AuthConfig(enabled=True))


def test_config_env_overrides_and_secret_guard(tmp_path: Path) -> None:
    p = tmp_path / "forge.yaml"
    p.write_text("models:\n  - id: m\n    version: '1'\ngateway:\n  port: 9000\n", encoding="utf-8")
    cfg = load_config(p, env={"FORGE_HOME": str(tmp_path), "FORGE_PORT": "9100", "FORGE_API_KEYS": "k1, k2"})
    assert cfg.gateway.port == 9100
    assert [k.get_secret_value() for k in cfg.auth.api_keys] == ["k1", "k2"]
    assert cfg.checkpoint_root == (tmp_path / "models" / "checkpoints").resolve()
    p.write_text("auth:\n  api_keys: [oops]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="environment"):
        load_config(p, env={})


def test_repo_config_parses() -> None:
    cfg = load_config(env={"FORGE_API_KEYS": "x"})
    assert cfg.models[0].id == "forge-tiny"
