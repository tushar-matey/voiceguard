"""Structured JSON logging with request-ID correlation and secret scrubbing."""

from __future__ import annotations

import contextvars
import json
import logging
from datetime import datetime, timezone
from typing import Any

from voiceguard.pipeline.redactor import redact_text

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "voiceguard_request_id",
    default="-",
)

_SAFE_EXTRA_KEYS = frozenset(
    {
        "request_id",
        "method",
        "path",
        "status_code",
        "duration_ms",
        "call_id",
        "policy_version",
        "audit_status",
        "risk_score",
        "replayed",
        "error_code",
        "exc_type",
        "active_audits",
        "rejected_audits",
    }
)


def sanitize_log_value(value: object) -> object:
    """Scrub potential secrets/PII from string values before emitting logs."""

    if isinstance(value, str):
        masked, _ = redact_text(value)
        return masked
    return value


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON with safe metadata fields only."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", request_id_var.get()),
            "message": sanitize_log_value(record.getMessage()),
        }
        for key in _SAFE_EXTRA_KEYS:
            if key in payload:
                continue
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = sanitize_log_value(val)

        if record.exc_info is not None and record.exc_info[0] is not None:
            payload["exc_type"] = record.exc_info[0].__name__

        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure the voiceguard logger with JsonLogFormatter."""

    logger = logging.getLogger("voiceguard")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    if not logger.handlers:
        stream_handler: logging.Handler = logging.StreamHandler()
        stream_handler.setFormatter(JsonLogFormatter())
        logger.addHandler(stream_handler)
    else:
        for existing_handler in logger.handlers:
            existing_handler.setFormatter(JsonLogFormatter())

    return logger
