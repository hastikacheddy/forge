"""On-disk model artifact: weights, tokenizer, config and metadata stored as
separate files, with SHA-256 checksums recorded in ``metadata.json`` and
verified on load.

Layout::

    <root>/<model_id>/<version>/
        model.pt         # state_dict only (loaded with weights_only=True)
        tokenizer.json
        config.json
        metadata.json    # parameter count, sizes, checksums, training metadata
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from models.architecture.transformer import ForgeGPT, ModelConfig
from models.tokenizer.bpe import BPETokenizer

WEIGHTS_FILE = "model.pt"
TOKENIZER_FILE = "tokenizer.json"
CONFIG_FILE = "config.json"
METADATA_FILE = "metadata.json"
ARTIFACT_FORMAT = 1

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


class ArtifactError(Exception):
    """Raised when an artifact is missing, malformed or fails verification."""


def validate_identifier(value: str, what: str) -> str:
    """Model ids and versions become path components, so restrict them."""
    if not _ID_RE.match(value) or ".." in value:
        raise ArtifactError(f"invalid {what}: {value!r}")
    return value


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_dir(root: Path, model_id: str, version: str) -> Path:
    validate_identifier(model_id, "model_id")
    validate_identifier(version, "version")
    d = (root / model_id / version).resolve()
    if root.resolve() not in d.parents:
        raise ArtifactError("artifact path escapes checkpoint root")
    return d


@dataclass
class LoadedArtifact:
    model: ForgeGPT
    tokenizer: BPETokenizer
    config: ModelConfig
    metadata: dict[str, Any]
    path: Path


def save_artifact(
    root: Path,
    model_id: str,
    version: str,
    model: ForgeGPT,
    tokenizer: BPETokenizer,
    training_metadata: dict[str, Any],
) -> Path:
    d = artifact_dir(root, model_id, version)
    d.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    torch.save(state, d / WEIGHTS_FILE)
    tokenizer.save(d / TOKENIZER_FILE)
    model.cfg.save(d / CONFIG_FILE)
    files = {name: sha256_file(d / name) for name in (WEIGHTS_FILE, TOKENIZER_FILE, CONFIG_FILE)}
    metadata = {
        "artifact_format": ARTIFACT_FORMAT,
        "model_id": model_id,
        "version": version,
        "architecture": model.cfg.architecture,
        "parameter_count": model.num_parameters(),
        "checkpoint_bytes": (d / WEIGHTS_FILE).stat().st_size,
        "context_length": model.cfg.context_length,
        "vocab_size": model.cfg.vocab_size,
        "checksums": files,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training": training_metadata,
    }
    (d / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return d


def read_metadata(d: Path) -> dict[str, Any]:
    p = d / METADATA_FILE
    if not p.is_file():
        raise ArtifactError(f"missing {METADATA_FILE} in {d}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ArtifactError(f"corrupt metadata: {e}") from e


def verify_artifact(d: Path) -> dict[str, Any]:
    meta = read_metadata(d)
    if meta.get("artifact_format") != ARTIFACT_FORMAT:
        raise ArtifactError(f"unsupported artifact_format {meta.get('artifact_format')}")
    for name, expected in meta.get("checksums", {}).items():
        p = d / name
        if not p.is_file():
            raise ArtifactError(f"missing file {name}")
        actual = sha256_file(p)
        if actual != expected:
            raise ArtifactError(f"checksum mismatch for {name}")
    return meta


def load_artifact(d: Path, device: str = "cpu", verify: bool = True) -> LoadedArtifact:
    meta = verify_artifact(d) if verify else read_metadata(d)
    try:
        cfg = ModelConfig.load(d / CONFIG_FILE)
        tok = BPETokenizer.load(d / TOKENIZER_FILE)
        state = torch.load(d / WEIGHTS_FILE, map_location=device, weights_only=True)
        if cfg.vocab_size != tok.vocab_size:
            raise ArtifactError(f"config vocab {cfg.vocab_size} != tokenizer vocab {tok.vocab_size}")
        model = ForgeGPT(cfg)
        model.load_state_dict(state, strict=True)
    except ArtifactError:
        raise
    except Exception as e:  # corrupt/incompatible files surface as a single error type
        raise ArtifactError(f"failed to load artifact {d}: {e}") from e
    model.to(device).eval()
    return LoadedArtifact(model=model, tokenizer=tok, config=cfg, metadata=meta, path=d)
