"""One directory per experiment run: raw measurements, configuration and metadata.

    metadata.json       profile, seed, machine, software versions, git commit, gateway configurations
    requests.jsonl.gz   one line per request, client timings joined with the server's own record
    samples.jsonl.gz    periodic queue, worker and host readings
    events.jsonl.gz     one line per non-request measurement (model loads, injected faults, ...)
    summary.json        everything the report uses, derived from the files above

Nothing here identifies the user or host: no host name, paths or keys.
"""

from __future__ import annotations

import gzip
import json
import platform
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import psutil

from forge_core.config import REPO_ROOT

RESULTS = REPO_ROOT / "benchmarks" / "results"


def _git(*args: str) -> str | None:
    for exe in ("git", r"C:\Program Files\Git\cmd\git.exe"):
        try:
            r = subprocess.run([exe, *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        return r.stdout.strip() if r.returncode == 0 else None
    return None


def machine_info() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    return {
        "platform": platform.platform(), "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(),
        "ram_total_mb": round(vm.total / 2**20), "ram_available_mb_at_start": round(vm.available / 2**20),
        "cpu_percent_at_start": psutil.cpu_percent(1.0),
        "on_mains_power": None if battery is None else battery.power_plugged,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("torch", "fastapi", "uvicorn", "httpx", "pydantic")},
    }


class Recorder:
    def __init__(self, experiment: str, profile: str, params: dict[str, Any], seed: int,
                 results_root: Path = RESULTS) -> None:
        self.started = datetime.now(timezone.utc)
        self.dir = results_root / f"{self.started:%Y%m%dT%H%M%SZ}-{experiment}"
        self.dir.mkdir(parents=True)
        status = _git("status", "--porcelain", "--", ".", ":!benchmarks/results")
        self.meta: dict[str, Any] = {
            "experiment": experiment, "profile": profile, "seed": seed, "params": params,
            "started_at": self.started.isoformat(timespec="seconds"),
            "git_commit": _git("rev-parse", "HEAD"), "git_dirty": None if status is None else bool(status),
            "machine": machine_info(), "gateway_configs": {}, "notes": [],
        }
        self._files = {n: gzip.open(self.dir / f"{n}.jsonl.gz", "wt", encoding="utf-8", newline="\n")
                       for n in ("requests", "samples", "events")}
        self.kept: dict[str, list[dict[str, Any]]] = {"requests": [], "samples": [], "events": []}

    def write(self, stream: str, rows: list[dict[str, Any]], **labels: Any) -> None:
        f = self._files[stream]
        for r in rows:
            row = {**labels, **_rounded(r)}
            self.kept[stream].append(row)  # so summaries use exactly what is saved
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    def event(self, kind: str, **data: Any) -> dict[str, Any]:
        row = {"kind": kind, **data}
        self.write("events", [row])
        return row

    def note(self, text: str) -> None:
        self.meta["notes"].append(text)

    def close(self, summary: dict[str, Any] | None, error: str | None = None) -> None:
        for f in self._files.values():
            f.close()
        self.meta["duration_s"] = round((datetime.now(timezone.utc) - self.started).total_seconds(), 1)
        self.meta["completed"] = error is None
        if error:
            self.meta["error"] = error
        _dump(self.dir / "metadata.json", self.meta)
        if summary is not None:
            _dump(self.dir / "summary.json", _rounded(summary))


def _dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_without_local_paths(obj), indent=1) + "\n", encoding="utf-8", newline="\n")


def _without_local_paths(x: Any) -> Any:
    """Results are published; directories on this machine contain the user's name."""
    if isinstance(x, dict):
        return {k: _without_local_paths(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_without_local_paths(v) for v in x]
    if isinstance(x, str):
        for name, d in (("<tmp>", tempfile.gettempdir()), ("<repo>", str(REPO_ROOT)), ("<home>", str(Path.home()))):
            x = re.sub(re.escape(d), lambda _: name, x, flags=re.IGNORECASE)
    return x


def _rounded(x: Any) -> Any:
    if isinstance(x, float):
        return round(x, 6)
    if isinstance(x, dict):
        return {str(k): _rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rounded(v) for v in x]
    return x


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
