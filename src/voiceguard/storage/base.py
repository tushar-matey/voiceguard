"""Abstract AuditStore protocol, query types, and storage exceptions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from voiceguard.schemas.audit import AuditStatus, AuditVerdict, Severity
from voiceguard.schemas.call_record import CallType, NormalizedCall


class StorageError(Exception):
    """Base exception for VoiceGuard persistence failures."""


class PayloadConflictError(StorageError):
    """Raised when (call_id, policy_version) is re-submitted with a different payload_hash."""

    def __init__(
        self,
        *,
        call_id: str,
        policy_version: str,
        existing_hash: str,
        incoming_hash: str,
    ) -> None:
        self.call_id = call_id
        self.policy_version = policy_version
        self.existing_hash = existing_hash
        self.incoming_hash = incoming_hash
        super().__init__(
            f"Conflicting payload for call_id={call_id!r}, policy_version={policy_version!r}: "
            f"existing_hash={existing_hash[:12]}..., incoming_hash={incoming_hash[:12]}..."
        )


class StorageBusyError(StorageError):
    """Raised when a storage write lock cannot be acquired within busy_timeout."""


@dataclass(frozen=True, slots=True)
class PersistResult:
    """Outcome of an idempotent save_or_get operation."""

    verdict: AuditVerdict
    created: bool
    replayed: bool


@dataclass(frozen=True, slots=True)
class StoredAuditRecord:
    """Full persisted audit record (containing only redacted normalized call data)."""

    call_id: str
    policy_version: str
    payload_hash: str
    normalized_call: NormalizedCall
    verdict: AuditVerdict
    created_at_utc: datetime
    updated_at_utc: datetime


@dataclass(frozen=True, slots=True)
class AuditFilter:
    """Query filters for listing persisted audit verdicts."""

    status: AuditStatus | None = None
    severity: Severity | None = None
    call_type: CallType | None = None
    agent_id: str | None = None
    limit: int = 50
    offset: int = 0


@dataclass(frozen=True, slots=True)
class AuditStats:
    """Aggregated counts across persisted audit verdicts."""

    total_calls: int
    counts_by_status: dict[str, int]
    total_findings: int
    total_redactions: int


class AuditStore(Protocol):
    """Persistence contract enabling seamless migration (e.g., SQLite -> PostgresAuditStore)."""

    def save_or_get(
        self,
        normalized_call: NormalizedCall,
        verdict: AuditVerdict,
    ) -> PersistResult:
        """Persist a new audit or return the stored verdict on identical replay."""

    def get_verdict(
        self,
        call_id: str,
        policy_version: str | None = None,
    ) -> AuditVerdict | None:
        """Fetch an audit verdict by call_id (and optional policy_version)."""

    def get_record(
        self,
        call_id: str,
        policy_version: str | None = None,
    ) -> StoredAuditRecord | None:
        """Fetch the full redacted stored record by call_id (and optional policy_version)."""

    def list_verdicts(self, filters: AuditFilter | None = None) -> list[AuditVerdict]:
        """List stored audit verdicts matching optional filters."""

    def get_stats(self) -> AuditStats:
        """Return aggregate audit counts."""

    def schema_version(self) -> int:
        """Return the current applied database schema migration version."""

    def close(self) -> None:
        """Release underlying database resources."""
