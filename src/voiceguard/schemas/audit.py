"""Typed audit verdict, finding, and semantic signal schemas for VoiceGuard."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from voiceguard.schemas.call_record import IntegrityWarning


class AuditStatus(str, Enum):
    """Terminal and tracked lifecycle states for an audited call."""

    AUDITED_PASS = "AUDITED_PASS"
    AUDITED_VIOLATION = "AUDITED_VIOLATION"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    REJECTED_INVALID = "REJECTED_INVALID"
    FAILED_RETRYABLE = "FAILED_RETRYABLE"


class Severity(str, Enum):
    """Severity levels ordered from lowest to highest impact."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


SEVERITY_RANK: dict[Severity, int] = {
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class EvaluatorSource(str, Enum):
    """Origin of a policy finding."""

    DETERMINISTIC = "DETERMINISTIC"
    SEMANTIC = "SEMANTIC"


class SemanticStatus(str, Enum):
    """Outcome of the optional isolated semantic evaluator."""

    NOT_RUN = "NOT_RUN"
    SAFE = "SAFE"
    FLAGGED = "FLAGGED"
    UNCERTAIN = "UNCERTAIN"
    UNAVAILABLE = "UNAVAILABLE"


class _StrictAuditModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class PolicyFinding(_StrictAuditModel):
    """Explainable per-rule audit finding referencing redacted evidence only."""

    rule_id: str
    policy_version: str
    evaluator_version: str
    source: EvaluatorSource
    severity: Severity
    title: str
    description: str
    evidence: list[str] = Field(default_factory=list)
    segment_indices: list[int] = Field(default_factory=list)
    tool_event_indices: list[int] = Field(default_factory=list)


class SemanticSignal(_StrictAuditModel):
    """Recorded output and provenance from the optional semantic evaluator."""

    status: SemanticStatus
    evaluator_id: str
    evaluator_version: str
    model_version: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    rationale: str | None = None
    ambiguous_triggers: list[str] = Field(default_factory=list)
    error: str | None = None


class AuditVerdict(_StrictAuditModel):
    """Immutable, versioned audit decision produced for a normalized call."""

    call_id: str
    policy_version: str
    deterministic_evaluator_version: str
    payload_hash: str = Field(min_length=64, max_length=64)
    status: AuditStatus
    highest_severity: Severity | None = None
    risk_score: int = Field(ge=0, le=100)
    findings: list[PolicyFinding] = Field(default_factory=list)
    semantic_signal: SemanticSignal
    integrity_warnings: list[IntegrityWarning] = Field(default_factory=list)
    redaction_count: int = Field(default=0, ge=0)
    replayed: bool = False
