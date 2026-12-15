"""Run a real gateway (``python -m apps.gateway``) in its own process and home directory."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import httpx
import psutil
import yaml

from forge_core.config import REPO_ROOT, load_config
from models.registry.registry import ModelRegistry

MODEL = "forge-tiny"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class LoadRejected(RuntimeError):
    """The gateway started, but refused to load a model (usually not enough free memory)."""


class Gateway:
    """``overrides`` is merged over ``configs/forge.yaml``. Use as an async context manager."""

    def __init__(self, home: Path, overrides: dict[str, Any], *, extra_versions: dict[str, list[str]] | None = None,
                 start_timeout_s: float = 90.0) -> None:
        base = yaml.safe_load((REPO_ROOT / "configs" / "forge.yaml").read_text(encoding="utf-8"))
        # The load generator is one client, so the per-key rate limit would be what gets measured.
        self.config = merge(merge(base, {"rate_limit": {"enabled": False}, "resources": {"gpu": "off"}}), overrides)
        self.home = home
        self.extra_versions = extra_versions or {}
        self.start_timeout_s = start_timeout_s
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self._key = secrets.token_hex(16)
        self.headers = {"Authorization": f"Bearer {self._key}"}
        self.admin: httpx.AsyncClient
        self.proc: subprocess.Popen | None = None
        self.ready_after_s: float | None = None

    # ------------------------------------------------------------------ lifecycle
    def _prepare(self) -> dict[str, str]:
        """Give every configured model an artifact in this run's private checkpoint root."""
        self.home.mkdir(parents=True, exist_ok=True)
        root = self.home / "checkpoints"
        source = REPO_ROOT / self.config["checkpoint_root"] / MODEL / "1.0.0"
        for m in self.config["models"]:
            for v in [m["version"], *self.extra_versions.get(m["id"], [])]:
                if not (root / m["id"] / v).exists():
                    _clone_artifact(source, root / m["id"] / v, m["id"], v)
        path = self.home / "forge.yaml"
        path.write_text(yaml.safe_dump(self.config | {"checkpoint_root": "checkpoints"}), encoding="utf-8")
        env = os.environ | {"FORGE_HOME": str(self.home), "FORGE_CONFIG": str(path), "FORGE_PORT": str(self.port),
                            "FORGE_API_KEYS": "", "FORGE_ADMIN_API_KEYS": self._key, "FORGE_LOG_LEVEL": "INFO"}
        env.pop("FORGE_EXECUTION_MODE", None)
        if self.extra_versions:
            cfg = load_config(path, env)
            reg = ModelRegistry(cfg.registry.db_path, cfg.checkpoint_root)
            for mid, versions in self.extra_versions.items():
                for v in versions:
                    reg.register(mid, v)
            reg.close()
        return env

    async def __aenter__(self) -> Gateway:
        env = self._prepare()
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        with (self.home / "gateway.log").open("ab") as out:
            self.proc = subprocess.Popen([sys.executable, "-m", "apps.gateway"], cwd=REPO_ROOT, env=env, stdout=out,
                                         stderr=subprocess.STDOUT, creationflags=flags)
        t0 = time.perf_counter()
        self.admin = httpx.AsyncClient(base_url=self.url, headers=self.headers, timeout=120)
        try:
            while not await self._all_serving():
                if self.proc.poll() is not None:
                    raise RuntimeError(f"gateway exited with {self.proc.returncode}; see {self.home / 'gateway.log'}")
                if why := self._load_rejected():
                    raise LoadRejected(why)
                if time.perf_counter() - t0 > self.start_timeout_s:
                    raise TimeoutError(f"gateway was not ready in time; see {self.home / 'gateway.log'}")
                await asyncio.sleep(0.05)
        except BaseException:
            await self.__aexit__(None, None, None)
            raise
        self.ready_after_s = time.perf_counter() - t0
        return self

    def _load_rejected(self) -> str | None:
        for line in (self.home / "gateway.log").read_text(encoding="utf-8", errors="replace").splitlines():
            if '"initial model load rejected"' in line:
                return str(json.loads(line)["error"])
        return None

    async def _all_serving(self) -> bool:
        with contextlib.suppress(httpx.TransportError):
            if (await self.admin.get("/ready")).status_code == 200:
                return all(w["state"] in ("READY", "BUSY") for w in await self.workers())
        return False

    async def __aexit__(self, *_: object) -> None:
        await self.admin.aclose()
        p = self.proc
        if p is None or p.poll() is not None:
            return
        children = psutil.Process(p.pid).children(recursive=True)
        with contextlib.suppress(OSError):
            p.send_signal(signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGTERM)
        try:
            await asyncio.to_thread(p.wait, 20)
        except subprocess.TimeoutExpired:
            p.kill()
            await asyncio.to_thread(p.wait, 10)
        # Workers exit when the gateway goes away; make sure before the next run starts.
        _, alive = await asyncio.to_thread(psutil.wait_procs, children, 5)
        for c in alive:
            with contextlib.suppress(psutil.NoSuchProcess):
                c.kill()

    # ------------------------------------------------------------------ inspection
    async def workers(self) -> list[dict[str, Any]]:
        return (await self.admin.get("/admin/workers")).json()["workers"]

    async def queue(self, model: str = MODEL) -> dict[str, Any]:
        return next(m for m in (await self.admin.get("/admin/queue")).json()["models"] if m["model_id"] == model)

    async def idle(self, timeout_s: float = 60.0) -> bool:
        async def ok() -> bool:
            return all(m["waiting"] == 0 and m["active"] == 0
                       for m in (await self.admin.get("/admin/queue")).json()["models"])
        return await wait_for(ok, timeout_s, 0.02) is not None

    async def busy_slot_seconds(self) -> dict[str, float]:
        """Seconds of occupied slot time per worker since it was created."""
        text = (await self.admin.get("/metrics")).text
        return {m[1]: float(m[2]) for m in
                re.finditer(r'^forge_worker_busy_slot_seconds_total\{[^}]*worker_id="([^"]+)"[^}]*\} (\S+)', text, re.M)}

    def log_lines(self, name: str = "gateway.log") -> list[dict[str, Any]]:
        out = []
        for line in (self.home / name).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("{"):
                with contextlib.suppress(ValueError):
                    out.append(json.loads(line))
        return out

    def worker_log_lines(self) -> list[dict[str, Any]]:
        d = self.home / "var" / "workers"
        return [x for p in sorted(d.glob("*.log")) for x in self.log_lines(str(p.relative_to(self.home)))]

    def finished_requests(self) -> dict[str, dict[str, Any]]:
        """The gateway's own summary of each request, by request id."""
        keep = ("status", "code", "queue_wait_s", "inference_s", "ttft_s", "duration_s", "worker_id", "attempts")
        return {x["request_id"]: {k: x[k] for k in keep if k in x} for x in self.log_lines()
                if x.get("stage") == "finished"}


def _clone_artifact(src: Path, dst: Path, model_id: str, version: str) -> None:
    """Copy the trained artifact under another id/version (same weights; checksums stay valid)."""
    shutil.copytree(src, dst)
    meta = json.loads((dst / "metadata.json").read_text(encoding="utf-8"))
    meta["model_id"], meta["version"] = model_id, version
    (dst / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


async def wait_for(check: Callable[[], Any], timeout_s: float, interval_s: float = 0.01) -> float | None:
    """Seconds until ``await check()`` is true, or None on timeout."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if await check():
            return time.perf_counter() - t0
        await asyncio.sleep(interval_s)
    return None
