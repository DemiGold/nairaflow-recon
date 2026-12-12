"""Structured (JSON-lines) logging for NairaFlow Recon.

Every log record is emitted as one JSON object so logs can be filtered and
aggregated by machines. Extra context is passed with ``extra={"ctx": {...}}``.

Privacy rule: never log full account numbers, customer names or raw file
contents. Log identifiers, counts and masked values only.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="seconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        ctx = getattr(record, "ctx", None)
        if isinstance(ctx, dict):
            payload.update(ctx)
        if record.exc_info:
            payload["exc_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Configure the root ``nairaflow`` logger once (idempotent)."""
    logger = logging.getLogger("nairaflow")
    if any(getattr(h, "_nairaflow", False) for h in logger.handlers):
        logger.setLevel(level)
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    handler._nairaflow = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the ``nairaflow`` namespace."""
    return logging.getLogger(f"nairaflow.{name}")
