"""SQLite model registry.

A registration records an artifact that already exists under the configured
checkpoint root. Clients never supply paths: a model is addressed by
``(model_id, version)``, both restricted to ``[a-z0-9._-]`` and resolved
inside the checkpoint root by ``artifact_dir``.

Registration verifies every checksum in the artifact's metadata. A version
is immutable: registering the same version with different weights fails.

Lifecycle status (persistent): ``validated`` -> ``invalid`` (re-verification
failed) | ``retired`` (withdrawn by an operator). Runtime load state
(loading/loaded/unloaded) is held by the control plane, not stored here.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from models.registry.artifact import (
    CONFIG_FILE,
    TOKENIZER_FILE,
    WEIGHTS_FILE,
    ArtifactError,
    artifact_dir,
    verify_artifact,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    model_id         TEXT NOT NULL,
    version          TEXT NOT NULL,
    architecture     TEXT NOT NULL,
    artifact_relpath TEXT NOT NULL,
    checkpoint_file  TEXT NOT NULL,
    tokenizer_file   TEXT NOT NULL,
    config_json      TEXT NOT NULL,
    parameter_count  INTEGER NOT NULL,
    checkpoint_bytes INTEGER NOT NULL,
    context_length   INTEGER NOT NULL,
    training_json    TEXT NOT NULL,
    checksum         TEXT NOT NULL,
    registered_at    TEXT NOT NULL,
    status           TEXT NOT NULL,
    status_reason    TEXT,
    PRIMARY KEY (model_id, version)
);
"""

STATUSES = ("validated", "invalid", "retired")


class RegistryError(Exception):
    code = "registry_error"


class ModelNotRegistered(RegistryError):
    code = "model_not_found"


class VersionConflict(RegistryError):
    code = "version_conflict"


class ModelInvalid(RegistryError):
    code = "model_invalid"


@dataclass(frozen=True)
class ModelRecord:
    model_id: str
    version: str
    architecture: str
    artifact_relpath: str
    checkpoint_file: str
    tokenizer_file: str
    config: dict[str, Any]
    parameter_count: int
    checkpoint_bytes: int
    context_length: int
    training: dict[str, Any]
    checksum: str
    registered_at: str
    status: str
    status_reason: str | None

    def summary(self) -> dict[str, Any]:
        """Public view (no training config dump)."""
        t = self.training
        return {
            "model_id": self.model_id, "version": self.version, "architecture": self.architecture,
            "parameter_count": self.parameter_count, "checkpoint_bytes": self.checkpoint_bytes,
            "context_length": self.context_length, "checksum": self.checksum,
            "registered_at": self.registered_at, "status": self.status, "status_reason": self.status_reason,
            "training": {k: t[k] for k in ("final_val_loss", "train_seconds", "tokens_seen") if k in t},
        }


def _version_key(v: str) -> tuple:
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in v.split("."))


class ModelRegistry:
    def __init__(self, db_path: Path | str, checkpoint_root: Path) -> None:
        self.root = checkpoint_root.resolve()
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            if str(db_path) != ":memory:":
                self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------------ queries
    def _row(self, r: sqlite3.Row) -> ModelRecord:
        return ModelRecord(
            model_id=r["model_id"], version=r["version"], architecture=r["architecture"],
            artifact_relpath=r["artifact_relpath"], checkpoint_file=r["checkpoint_file"],
            tokenizer_file=r["tokenizer_file"], config=json.loads(r["config_json"]),
            parameter_count=r["parameter_count"], checkpoint_bytes=r["checkpoint_bytes"],
            context_length=r["context_length"], training=json.loads(r["training_json"]),
            checksum=r["checksum"], registered_at=r["registered_at"], status=r["status"],
            status_reason=r["status_reason"],
        )

    def get(self, model_id: str, version: str) -> ModelRecord:
        with self._lock:
            r = self._db.execute("SELECT * FROM models WHERE model_id=? AND version=?",
                                 (model_id, version)).fetchone()
        if r is None:
            raise ModelNotRegistered(f"model {model_id!r} version {version!r} is not registered")
        return self._row(r)

    def list(self, model_id: str | None = None) -> list[ModelRecord]:
        with self._lock:
            if model_id is None:
                rows = self._db.execute("SELECT * FROM models").fetchall()
            else:
                rows = self._db.execute("SELECT * FROM models WHERE model_id=?", (model_id,)).fetchall()
        recs = [self._row(r) for r in rows]
        return sorted(recs, key=lambda m: (m.model_id, _version_key(m.version)))

    def resolve(self, model_id: str, version: str | None = None) -> ModelRecord:
        """Explicit version, or the highest validated version."""
        if version is not None:
            rec = self.get(model_id, version)
        else:
            candidates = [m for m in self.list(model_id) if m.status == "validated"]
            if not candidates:
                raise ModelNotRegistered(f"no validated version of model {model_id!r} is registered")
            rec = candidates[-1]
        if rec.status != "validated":
            raise ModelInvalid(f"model {model_id!r} version {rec.version!r} is {rec.status}: {rec.status_reason}")
        return rec

    def path_of(self, rec: ModelRecord) -> Path:
        return artifact_dir(self.root, rec.model_id, rec.version)

    # ------------------------------------------------------------------ mutations
    def register(self, model_id: str, version: str) -> tuple[ModelRecord, bool]:
        """Register an artifact found under the checkpoint root.

        Returns ``(record, created)``. Idempotent for an identical artifact.
        """
        d = artifact_dir(self.root, model_id, version)  # validates identifiers, confines the path
        if not d.is_dir():
            raise ModelNotRegistered(f"no artifact directory for {model_id}@{version}")
        try:
            meta = verify_artifact(d)
        except ArtifactError as e:
            raise ModelInvalid(f"artifact failed verification: {e}") from e
        if meta.get("model_id") != model_id or meta.get("version") != version:
            raise ModelInvalid("artifact metadata does not match its directory")
        checksum = meta["checksums"][WEIGHTS_FILE]
        try:
            existing = self.get(model_id, version)
        except ModelNotRegistered:
            existing = None
        if existing is not None:
            if existing.checksum != checksum:
                raise VersionConflict(f"{model_id}@{version} is already registered with different weights; "
                                      "register a new version instead")
            return existing, False
        config = json.loads((d / CONFIG_FILE).read_text(encoding="utf-8"))
        with self._lock:
            self._db.execute(
                "INSERT INTO models VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (model_id, version, meta["architecture"], d.relative_to(self.root).as_posix(), WEIGHTS_FILE,
                 TOKENIZER_FILE, json.dumps(config), meta["parameter_count"], meta["checkpoint_bytes"],
                 meta["context_length"], json.dumps(meta.get("training", {})), checksum,
                 datetime.now(timezone.utc).isoformat(), "validated", None),
            )
        return self.get(model_id, version), True

    def set_status(self, model_id: str, version: str, status: str, reason: str | None = None) -> ModelRecord:
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}")
        self.get(model_id, version)
        with self._lock:
            self._db.execute("UPDATE models SET status=?, status_reason=? WHERE model_id=? AND version=?",
                             (status, reason, model_id, version))
        return self.get(model_id, version)

    def reverify(self, rec: ModelRecord) -> ModelRecord:
        """Re-check checksums before a load; marks the record invalid on failure."""
        d = self.path_of(rec)
        try:
            meta = verify_artifact(d)
            if meta["checksums"][WEIGHTS_FILE] != rec.checksum:
                raise ArtifactError("weights differ from the registered checksum")
        except (ArtifactError, KeyError, OSError) as e:
            self.set_status(rec.model_id, rec.version, "invalid", str(e))
            raise ModelInvalid(f"{rec.model_id}@{rec.version} failed re-verification: {e}") from e
        return rec
