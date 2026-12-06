"""Runtime configuration loaded from environment variables with safe localhost defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _parse_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {value}")
    return value


def _parse_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    """Typed application configuration for the VoiceGuard API and audit engine."""

    db_path: str = "voiceguard.db"
    busy_timeout_ms: int = 5_000
    max_request_bytes: int = 1_048_576
    max_concurrent_audits: int = 16
    backpressure_timeout_ms: int = 25
    semantic_timeout_seconds: float = 1.0
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Settings:
        """Build Settings from VOICEGUARD_* environment variables."""

        return cls(
            db_path=os.getenv("VOICEGUARD_DB_PATH", "voiceguard.db"),
            busy_timeout_ms=_parse_int("VOICEGUARD_BUSY_TIMEOUT_MS", 5_000, minimum=0),
            max_request_bytes=_parse_int("VOICEGUARD_MAX_REQUEST_BYTES", 1_048_576, minimum=256),
            max_concurrent_audits=_parse_int("VOICEGUARD_MAX_CONCURRENT_AUDITS", 16, minimum=1),
            backpressure_timeout_ms=_parse_int(
                "VOICEGUARD_BACKPRESSURE_TIMEOUT_MS", 25, minimum=0
            ),
            semantic_timeout_seconds=_parse_float(
                "VOICEGUARD_SEMANTIC_TIMEOUT_SECONDS", 1.0, minimum=0.0
            ),
            host=os.getenv("VOICEGUARD_HOST", "127.0.0.1"),
            port=_parse_int("VOICEGUARD_PORT", 8000, minimum=1),
            log_level=os.getenv("VOICEGUARD_LOG_LEVEL", "INFO").upper(),
        )
