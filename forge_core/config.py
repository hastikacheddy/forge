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
from typing import Literal, Mapping

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

REPO_ROOT = Path(__file__).resolve().parents[1]


class _Strict(BaseModel):
    """A misspelt setting is an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid")


class ServedModel(_Strict):
    id: str
    version: str | None = None  # None => highest validated version in the registry
    backend: str = "pytorch"
    device: str = "cpu"
    replicas: int = Field(1, ge=0, le=16)  # worker processes (workers mode)
    max_concurrency: int = Field(1, ge=1, le=64)  # per worker (workers mode) / per model (in_process)
    torch_threads: int | None = Field(None, ge=1)
    backend_options: dict = Field(default_factory=dict)  # passed to the backend's constructor; unknown names fail the load


class RestartPolicyConfig(_Strict):
    max_restarts: int = Field(3, ge=0)
    window_s: float = Field(300.0, gt=0)
    backoff_initial_s: float = Field(0.5, ge=0)
    backoff_max_s: float = Field(30.0, ge=0)


class WorkersConfig(_Strict):
    max_workers: int = Field(4, ge=1, le=64)  # across all models
    heartbeat_interval_s: float = Field(1.0, gt=0)
    heartbeat_timeout_s: float = Field(5.0, gt=0)
    startup_timeout_s: float = Field(60.0, gt=0)
    shutdown_grace_s: float = Field(10.0, ge=0)
    drain_timeout_s: float = Field(30.0, ge=0)
    log_dir: Path = Path("var/workers")
    restart: RestartPolicyConfig = Field(default_factory=RestartPolicyConfig)


class RegistryConfig(_Strict):
    db_path: Path = Path("var/registry.db")
    auto_register: bool = True  # register configured models found under checkpoint_root at startup


class ExecutionConfig(_Strict):
    mode: Literal["workers", "in_process"] = "workers"


class PriorityConfig(_Strict):
    default: int = Field(5, ge=0, le=9)
    max_client: int = Field(7, ge=0, le=9)  # client keys are clamped to this; admin keys may use up to 9
    aging_s: float = Field(10.0, ge=0)  # +1 effective priority per aging_s waited (0 disables aging)


class ResourceAwareConfig(_Strict):
    load_weight: float = Field(1.0, ge=0)
    cpu_weight: float = Field(1.0, ge=0)
    memory_weight: float = Field(0.5, ge=0)
    worker_rss_ceiling_mb: float = Field(1024.0, gt=0)
    worker_cpu_ceiling_percent: float = Field(90.0, gt=0)


class SchedulerConfig(_Strict):
    policy: Literal["fifo", "least_loaded", "resource_aware", "priority"] = "least_loaded"
    max_queue_per_model: int = Field(16, ge=0)
    max_queue_total: int = Field(64, ge=0)
    priority: PriorityConfig = Field(default_factory=PriorityConfig)
    resource_aware: ResourceAwareConfig = Field(default_factory=ResourceAwareConfig)


class AdmissionConfig(_Strict):
    enabled: bool = True
    min_available_memory_mb: float = Field(512.0, ge=0)
    max_memory_percent: float = Field(95.0, gt=0, le=100)
    max_cpu_percent: float = Field(98.0, gt=0, le=100)  # averaged over resources.cpu_window_s
    max_in_flight: int = Field(64, ge=1)  # running + queued requests across all models
    worker_memory_estimate_mb: float = Field(300.0, gt=0)  # used to admit model loads


class ResourcesConfig(_Strict):
    sample_interval_s: float = Field(1.0, gt=0)
    cpu_window_s: float = Field(5.0, gt=0)
    gpu: Literal["auto", "off"] = "auto"
    gpu_interval_s: float = Field(5.0, gt=0)


class CircuitBreakerConfig(_Strict):
    enabled: bool = True
    failure_threshold: int = Field(5, ge=1)  # consecutive infrastructure failures that open the circuit
    open_s: float = Field(10.0, gt=0)  # how long requests are rejected before a probe is allowed
    half_open_max: int = Field(1, ge=1)  # concurrent probe requests while half-open


class ReliabilityConfig(_Strict):
    # Re-dispatch a request to another worker only if nothing has been sent to the
    # client yet (no token produced). 0 disables retries.
    max_retries: int = Field(1, ge=0, le=3)
    # A running request whose worker sends nothing (no token, no terminal message)
    # for this long is treated as stuck: it is cancelled and the worker is checked.
    stall_timeout_s: float = Field(30.0, gt=0)
    # After a cancel, the worker must confirm the request ended within this time,
    # otherwise the worker is recycled (killed and restarted) to free its slot.
    cancel_grace_s: float = Field(5.0, gt=0)
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)


class RoutingConfig(_Strict):
    aliases: dict[str, str] = Field(default_factory=dict)  # e.g. {"default": "forge-tiny"}


class GatewayConfig(_Strict):
    host: str = "127.0.0.1"
    port: int = 8000
    request_timeout_s: float = Field(60.0, gt=0)
    max_request_timeout_s: float = Field(300.0, gt=0)
    max_waiting_per_model: int = Field(8, ge=0)
    default_max_tokens: int = Field(64, ge=1)
    max_messages: int = Field(64, ge=1)
    max_message_chars: int = Field(8_000, ge=1)


class AuthConfig(_Strict):
    enabled: bool = True
    api_keys: list[SecretStr] = Field(default_factory=list)
    admin_api_keys: list[SecretStr] = Field(default_factory=list)


class RateLimitConfig(_Strict):
    enabled: bool = True
    requests_per_minute: float = Field(120.0, gt=0)
    burst: int = Field(20, ge=1)


class ForgeConfig(_Strict):
    checkpoint_root: Path = Path("models/checkpoints")
    models: list[ServedModel] = Field(default_factory=list)
    gateway: GatewayConfig = Field(default_factory=GatewayConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    workers: WorkersConfig = Field(default_factory=WorkersConfig)
    registry: RegistryConfig = Field(default_factory=RegistryConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    admission: AdmissionConfig = Field(default_factory=AdmissionConfig)
    resources: ResourcesConfig = Field(default_factory=ResourcesConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    reliability: ReliabilityConfig = Field(default_factory=ReliabilityConfig)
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
    if "FORGE_EXECUTION_MODE" in env:
        cfg.execution.mode = env["FORGE_EXECUTION_MODE"]  # type: ignore[assignment]
    resolve_paths(cfg, home)
    return cfg


def resolve_paths(cfg: ForgeConfig, home: Path = REPO_ROOT) -> ForgeConfig:
    """Make relative paths absolute against ``home`` (idempotent)."""
    if not cfg.checkpoint_root.is_absolute():
        cfg.checkpoint_root = (home / cfg.checkpoint_root).resolve()
    if str(cfg.registry.db_path) != ":memory:" and not cfg.registry.db_path.is_absolute():
        cfg.registry.db_path = (home / cfg.registry.db_path).resolve()
    if not cfg.workers.log_dir.is_absolute():
        cfg.workers.log_dir = (home / cfg.workers.log_dir).resolve()
    return cfg
