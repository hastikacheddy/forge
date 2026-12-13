"""Register (or list) models in the FORGE registry.

    python scripts/register_model.py forge-tiny 1.0.0
    python scripts/register_model.py --list
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from forge_core.config import load_config  # noqa: E402
from models.registry.registry import ModelRegistry, RegistryError  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_id", nargs="?")
    ap.add_argument("version", nargs="?")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    cfg = load_config(env={"FORGE_AUTH_ENABLED": "false"})
    reg = ModelRegistry(cfg.registry.db_path, cfg.checkpoint_root)
    if args.list:
        print(json.dumps([m.summary() for m in reg.list()], indent=2))
        return 0
    if not (args.model_id and args.version):
        ap.error("model_id and version are required")
    try:
        rec, created = reg.register(args.model_id, args.version)
    except RegistryError as e:
        print(f"error ({e.code}): {e}", file=sys.stderr)
        return 1
    print(("registered " if created else "already registered ") + json.dumps(rec.summary(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
