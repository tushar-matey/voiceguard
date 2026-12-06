"""Typed schemas and canonical hashing for post-call VoiceGuard envelopes."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_POLICY_VERSION = "synthetic-v1"

# Explicit resource bounds to enforce bounded memory/CPU per audit request.
MAX_ID_LENGTH = 128
MAX_SEGMENT_TEXT_CHARS = 8_000
MAX_SEGMENTS = 2_000
MAX_TOOL_EVENTS = 500
MAX_TOTAL_TEXT_CHARS = 250_000
MAX_ATTR_KEYS = 32
MAX_ATTR_VALUE_CHARS = 256

_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]+$")
_CONTROL_CHARS_STRICT = re.compile(r"[\x00-\x1f\x7f]")
_CONTROL_CHARS_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

ScalarValue = str | int | float | bool | None


class CallType(str, Enum):
    """Supported synthetic call categories for policy evaluation."""

    COLLECTIONS = "collections"
    ACCOUNT_RECOVERY = "account_recovery"
    LOAN_SERVICING = "loan_servicing"
    CUSTOMER_SUPPORT = "customer_support"
    GENERAL = "general"


class SpeakerRole(str, Enum):
    """Speaker roles inside a call transcript."""

    AGENT = "AGENT"
    USER = "USER"
    SYSTEM = "SYSTEM"


class ToolStatus(str, Enum):
    """Execution outcome of a structured tool/action event."""

    REQUESTED = "REQUESTED"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    DENIED = "DENIED"


class RedactionCategory(str, Enum):
    """Categories of sensitive values masked before persistence."""

    SECRET_TOKEN = "SECRET_TOKEN"
    PAN = "PAN"
    SSN = "SSN"
    OTP_PIN = "OTP_PIN"
    EMAIL = "EMAIL"
    PHONE = "PHONE"


class IntegrityWarningCode(str, Enum):
    """Non-fatal data integrity anomalies surfaced during normalization."""

    NAIVE_TIMESTAMP_ASSUMED_UTC = "NAIVE_TIMESTAMP_ASSUMED_UTC"
    DUPLICATE_SEGMENT_DROPPED = "DUPLICATE_SEGMENT_DROPPED"
    CONFLICTING_DUPLICATE_SEGMENT_ID = "CONFLICTING_DUPLICATE_SEGMENT_ID"
    DUPLICATE_TOOL_EVENT_DROPPED = "DUPLICATE_TOOL_EVENT_DROPPED"
    CONFLICTING_DUPLICATE_EVENT_ID = "CONFLICTING_DUPLICATE_EVENT_ID"
    OUT_OF_ORDER_SEGMENTS_NORMALIZED = "OUT_OF_ORDER_SEGMENTS_NORMALIZED"
    OUT_OF_ORDER_TOOL_EVENTS_NORMALIZED = "OUT_OF_ORDER_TOOL_EVENTS_NORMALIZED"
    SEQUENCE_GAP_DETECTED = "SEQUENCE_GAP_DETECTED"
    TIMESTAMP_SEQUENCE_MISMATCH = "TIMESTAMP_SEQUENCE_MISMATCH"
    PARTIAL_ORDERING_METADATA = "PARTIAL_ORDERING_METADATA"


def _validate_safe_id(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty")
    if len(stripped) > MAX_ID_LENGTH:
        raise ValueError(f"{field_name} exceeds max length {MAX_ID_LENGTH}")
    if not _SAFE_ID_PATTERN.fullmatch(stripped):
        raise ValueError(
            f"{field_name} contains invalid characters; allowed: [A-Za-z0-9._:-]"
        )
    return stripped


def _validate_bounded_dict(
    mapping: dict[str, ScalarValue],
    field_name: str,
) -> dict[str, ScalarValue]:
    if len(mapping) > MAX_ATTR_KEYS:
        raise ValueError(f"{field_name} exceeds max key count {MAX_ATTR_KEYS}")
    cleaned: dict[str, ScalarValue] = {}
    for raw_key, raw_val in mapping.items():
        key = raw_key.strip()
        if not key or len(key) > MAX_ID_LENGTH or _CONTROL_CHARS_STRICT.search(key):
            raise ValueError(f"{field_name} contains an invalid key")
        if isinstance(raw_val, str):
            if len(raw_val) > MAX_ATTR_VALUE_CHARS:
                raise ValueError(
                    f"{field_name}[{key!r}] exceeds max length {MAX_ATTR_VALUE_CHARS}"
                )
            if _CONTROL_CHARS_TEXT.search(raw_val):
                raise ValueError(f"{field_name}[{key!r}] contains invalid control characters")
        cleaned[key] = raw_val
    return cleaned


class _StrictBaseModel(BaseModel):
    """Base schema rejecting unknown fields and non-finite floats (NaN/Inf)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=False)


class CallMetadata(_StrictBaseModel):
    """Top-level call context accompanying transcript and tool events."""

    agent_id: str
    call_type: CallType = CallType.GENERAL
    caller_verified: bool = False
    started_at: datetime | None = None
    ended_at: datetime | None = None
    channel: str = Field(default="voice", min_length=1, max_length=32)
    locale: str = Field(default="en-US", min_length=2, max_length=16)
    attributes: dict[str, ScalarValue] = Field(default_factory=dict)

    @field_validator("agent_id")
    @classmethod
    def _check_agent_id(cls, value: str) -> str:
        return _validate_safe_id(value, "agent_id")

    @field_validator("channel", "locale")
    @classmethod
    def _check_short_strings(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped or _CONTROL_CHARS_STRICT.search(stripped):
            raise ValueError("field contains empty or control characters")
        return stripped

    @field_validator("attributes")
    @classmethod
    def _check_attributes(cls, value: dict[str, ScalarValue]) -> dict[str, ScalarValue]:
        return _validate_bounded_dict(value, "attributes")

    @model_validator(mode="after")
    def _check_time_bounds(self) -> CallMetadata:
        if self.started_at is not None and self.ended_at is not None:
            # Compare using UTC-aware or both-naive normalization safely.
            start = self.started_at
            end = self.ended_at
            if (start.tzinfo is None) == (end.tzinfo is None) and end < start:
                raise ValueError("ended_at must not be earlier than started_at")
            if (start.tzinfo is None) != (end.tzinfo is None):
                # Normalize naive side as UTC for deterministic comparison.
                from datetime import timezone

                s_utc = start.replace(tzinfo=timezone.utc) if start.tzinfo is None else start
                e_utc = end.replace(tzinfo=timezone.utc) if end.tzinfo is None else end
                if e_utc < s_utc:
                    raise ValueError("ended_at must not be earlier than started_at")
        return self


class TranscriptSegment(_StrictBaseModel):
    """Single utterance/turn in a post-call transcript."""

    segment_id: str | None = None
    sequence_no: int | None = Field(default=None, ge=0, le=100_000)
    timestamp: datetime | None = None
    speaker: SpeakerRole
    text: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("segment_id")
    @classmethod
    def _check_segment_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_safe_id(value, "segment_id")

    @field_validator("text")
    @classmethod
    def _check_text(cls, value: str) -> str:
        if _CONTROL_CHARS_TEXT.search(value):
            raise ValueError("transcript segment text contains invalid control characters")
        stripped = value.strip()
        if not stripped:
            raise ValueError("transcript segment text must not be empty")
        if len(stripped) > MAX_SEGMENT_TEXT_CHARS:
            raise ValueError(
                f"transcript segment text exceeds max length {MAX_SEGMENT_TEXT_CHARS}"
            )
        return stripped


class ToolEvent(_StrictBaseModel):
    """Structured tool/action execution event captured during the call."""

    event_id: str | None = None
    sequence_no: int | None = Field(default=None, ge=0, le=100_000)
    timestamp: datetime | None = None
    tool_name: str
    status: ToolStatus
    amount: float | None = Field(default=None, ge=0.0, le=10_000_000.0)
    currency: str | None = Field(default=None, min_length=3, max_length=8)
    parameters: dict[str, ScalarValue] = Field(default_factory=dict)

    @field_validator("event_id")
    @classmethod
    def _check_event_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_safe_id(value, "event_id")

    @field_validator("tool_name")
    @classmethod
    def _check_tool_name(cls, value: str) -> str:
        return _validate_safe_id(value, "tool_name")

    @field_validator("currency")
    @classmethod
    def _check_currency(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip().upper()
        if not re.fullmatch(r"^[A-Z]{3,8}$", stripped):
            raise ValueError("currency must be an alphabetic code such as USD or INR")
        return stripped

    @field_validator("parameters")
    @classmethod
    def _check_parameters(cls, value: dict[str, ScalarValue]) -> dict[str, ScalarValue]:
        return _validate_bounded_dict(value, "parameters")


class CallEnvelope(_StrictBaseModel):
    """Complete post-call audit submission envelope."""

    call_id: str
    policy_version: str = DEFAULT_POLICY_VERSION
    metadata: CallMetadata
    transcript: list[TranscriptSegment] = Field(min_length=1, max_length=MAX_SEGMENTS)
    tool_events: list[ToolEvent] = Field(default_factory=list, max_length=MAX_TOOL_EVENTS)

    @field_validator("call_id", "policy_version")
    @classmethod
    def _check_ids(cls, value: str, info: Any) -> str:
        return _validate_safe_id(value, str(info.field_name))

    @model_validator(mode="after")
    def _check_total_text_budget(self) -> CallEnvelope:
        total_chars = sum(len(seg.text) for seg in self.transcript)
        if total_chars > MAX_TOTAL_TEXT_CHARS:
            raise ValueError(
                f"total transcript length {total_chars} exceeds max {MAX_TOTAL_TEXT_CHARS}"
            )
        return self


class IntegrityWarning(_StrictBaseModel):
    """Explicit warning describing non-fatal input anomalies detected during normalization."""

    code: IntegrityWarningCode
    message: str
    count: int = Field(default=1, ge=1)


class RedactionEvent(_StrictBaseModel):
    """Metadata pointer for a redacted secret/PII match (never includes the raw secret)."""

    target: str
    target_index: int | None = None
    category: RedactionCategory
    pattern_id: str
    sha256_prefix: str = Field(min_length=12, max_length=16)


class NormalizedMetadata(_StrictBaseModel):
    """Normalized and redacted call metadata."""

    agent_id: str
    call_type: CallType
    caller_verified: bool
    started_at_utc: datetime | None = None
    ended_at_utc: datetime | None = None
    channel: str
    locale: str
    attributes: dict[str, ScalarValue] = Field(default_factory=dict)


class NormalizedSegment(_StrictBaseModel):
    """Canonicalized, redacted transcript segment."""

    normalized_index: int = Field(ge=0)
    ingest_index: int = Field(ge=0)
    segment_id: str | None = None
    sequence_no: int | None = None
    timestamp_utc: datetime | None = None
    speaker: SpeakerRole
    redacted_text: str
    confidence: float | None = None


class NormalizedToolEvent(_StrictBaseModel):
    """Canonicalized, redacted structured tool/action event."""

    normalized_index: int = Field(ge=0)
    ingest_index: int = Field(ge=0)
    event_id: str | None = None
    sequence_no: int | None = None
    timestamp_utc: datetime | None = None
    tool_name: str
    status: ToolStatus
    amount: float | None = None
    currency: str | None = None
    parameters: dict[str, ScalarValue] = Field(default_factory=dict)


class NormalizedCall(_StrictBaseModel):
    """Deterministic, redacted call representation consumed by policy evaluators."""

    call_id: str
    policy_version: str
    payload_hash: str = Field(min_length=64, max_length=64)
    metadata: NormalizedMetadata
    segments: list[NormalizedSegment]
    tool_events: list[NormalizedToolEvent]
    redactions: list[RedactionEvent] = Field(default_factory=list)
    integrity_warnings: list[IntegrityWarning] = Field(default_factory=list)


def canonical_payload_hash(envelope: CallEnvelope) -> str:
    """Compute a deterministic SHA-256 hex digest for a validated call envelope."""

    canonical_json = json.dumps(
        envelope.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
