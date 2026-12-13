"""Structured JSON logging with request/correlation IDs carried in contextvars."""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from datetime import datetime, timezone

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)
correlation_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("correlation_id", default=None)
# Set once per worker process; contextvars set before asyncio.run() are inherited by its tasks.
worker_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("worker_id", default=None)

_process_worker_id: str | None = None  # threads do not inherit contextvars; this covers them


def set_process_worker_id(worker_id: str) -> None:
    global _process_worker_id
    _process_worker_id = worker_id
    worker_id_var.set(worker_id)


_STD_ATTRS =set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime", "taskName"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        rid, cid = request_id_var.get(), correlation_id_var.get()
        if rid:
            out["request_id"] = rid
        if cid:
            out["correlation_id"] = cid
        wid = worker_id_var.get() or _process_worker_id
        if wid:
            out["worker_id"] = wid
        for k, v in record.__dict__.items():
            if k not in _STD_ATTRS and not k.startswith("_"):
                out[k] = v
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    for noisy in ("uvicorn.access",):
        logging.getLogger(noisy).setLevel(logging.WARNING)
