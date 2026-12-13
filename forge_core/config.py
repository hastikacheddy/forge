"""Configuration: YAML file + environment-variable overrides.

Precedence (highest first): environment variables, YAML file, defaults.

Environment variables:
  FORGE_CONFIG            path to the YAML file (default: configs/forge.yaml)
  FORGE_HOME              base directory for relative paths (default: repo root)
  FORGE_HOST, FORGE_PORT  gateway bind address
  FORGE_API_KEYS          comma-separated client API keys
  FORGE_ADMIN_API_KEYS    comma-separated admin API keys
  FORGE_AUTH_ENABLED      "true"/"false"
  FORGE_LOG_LEVEL         e.g. INFO, DEBUG

Secrets (API keys) are only read from the environment or an untracked file,
never from the committed YAML.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator

REPO_ROOT = Path(__file__).resolve().parents[1]


class ServedModel(BaseModel):
    id: str
    version: str
    backend: str = "pytorch"
    device: str = "cpu"
    max_concurrency: int = Field(1, ge=1, le=64)
    torch_threads: int | None = Field(None, ge=1)


class GatewayConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    request_timeout_s: float = Field(60.0, gt=0)
    max_request_timeout_s: float = Field(300.0, gt=0)
    max_waiting_per_model: int = Field(8, ge=0)
    default_max_tokens: int = Field(64, ge=1)
    max_messages: int = Field(64, ge=1)
    max_message_chars: int = Field(8_000, ge=1)


class AuthConfig(BaseModel):
    enabled: bool = True
    api_keys: list[SecretStr] = Field(default_factory=list)
    admin_api_keys: list[SecretStr] = Field(default_factory=list)


class RateLimitConfig(BaseModel):
    enabled: bool = True
    requests_per_minute: float = Field(120.0, gt=0)
    burst: int = Field(20, ge=1)


class ForgeConfig(BaseModel):
    checkpoint_root: Path = Path("models/checkpoints")
    models: list[ServedModel] = Field(default_factory=list)
    gateway: GatewayConfig = Field(default_factory=GatewayConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    log_level: str = "INFO"

    @field_validator("models")
    @classmethod
    def _unique_ids(cls, v: list[ServedModel]) -> list[ServedModel]:
        ids = [m.id for m in v]
        if len(ids) != len(set(ids)):
            raise ValueError("model ids must be unique")
        return v


def _split(v: str) -> list[str]:
    return [s.strip() for s in v.split(",") if s.strip()]


def load_config(path: Path | None = None, env: Mapping[str, str] | None = None) -> ForgeConfig:
    env = os.environ if env is None else env
    home = Path(env.get("FORGE_HOME", REPO_ROOT))
    path = path or Path(env.get("FORGE_CONFIG", home / "configs" / "forge.yaml"))
    data: dict = {}
    if path.is_file():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for secret_field in ("api_keys", "admin_api_keys"):
        if secret_field in data.get("auth", {}):
            raise ValueError(f"auth.{secret_field} must not be set in the config file; use environment variables")
    cfg = ForgeConfig.model_validate(data)

    if "FORGE_HOST" in env:
        cfg.gateway.host = env["FORGE_HOST"]
    if "FORGE_PORT" in env:
        cfg.gateway.port = int(env["FORGE_PORT"])
    if "FORGE_LOG_LEVEL" in env:
        cfg.log_level = env["FORGE_LOG_LEVEL"]
    if "FORGE_AUTH_ENABLED" in env:
        cfg.auth.enabled = env["FORGE_AUTH_ENABLED"].strip().lower() in ("1", "true", "yes")
    if "FORGE_API_KEYS" in env:
        cfg.auth.api_keys = [SecretStr(k) for k in _split(env["FORGE_API_KEYS"])]
    if "FORGE_ADMIN_API_KEYS" in env:
        cfg.auth.admin_api_keys = [SecretStr(k) for k in _split(env["FORGE_ADMIN_API_KEYS"])]
    if not cfg.checkpoint_root.is_absolute():
        cfg.checkpoint_root = (home / cfg.checkpoint_root).resolve()
    return cfg
