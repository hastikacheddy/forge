"""Run the gateway:  python -m apps.gateway [--config configs/forge.yaml]"""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from apps.gateway.app import create_app
from forge_core.config import load_config
from observability.logging.jsonlog import configure_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    configure_logging(cfg.log_level)
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.gateway.host, port=cfg.gateway.port, log_config=None,
                timeout_graceful_shutdown=10)


if __name__ == "__main__":
    main()
