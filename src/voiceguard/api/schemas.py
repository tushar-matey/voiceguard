"""HTTP response and error schemas for the VoiceGuard API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from voiceguard.schemas import AuditVerdict, NormalizedCall


class _ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ValidationIssue(_ApiModel):
    """Sanitized validation error item (never echoes raw request values)."""

    location: list[str]
    message: str
    error_type: str


class ErrorResponse(_ApiModel):
    """Structured error envelope returned across all non-2xx responses."""

    error: str
    message: str
    request_id: str
    details: list[ValidationIssue] = Field(default_factory=list)


class AuditListResponse(_ApiModel):
    """Paginated list of audit verdicts."""

    items: list[AuditVerdict]
    count: int


class StoredRecordResponse(_ApiModel):
    """Full redacted audit record returned by GET /v1/audits/{call_id}/record."""

    call_id: str
    policy_version: str
    payload_hash: str
    normalized_call: NormalizedCall
    verdict: AuditVerdict
    created_at_utc: datetime
    updated_at_utc: datetime


class AuditStatsResponse(_ApiModel):
    """Aggregate audit and admission-control telemetry."""

    total_calls: int
    counts_by_status: dict[str, int]
    total_findings: int
    total_redactions: int
    active_audits: int
    max_concurrent_audits: int
    rejected_audits: int


class HealthResponse(_ApiModel):
    """Liveness and storage readiness snapshot."""

    status: str
    schema_version: int
    journal_mode: str | None
    active_audits: int
    max_concurrent_audits: int
    total_calls: int
