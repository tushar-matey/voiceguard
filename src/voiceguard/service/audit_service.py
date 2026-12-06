"""Service coordinator connecting AuditEngine and AuditStore."""

from __future__ import annotations

from voiceguard.engine import AuditEngine
from voiceguard.schemas import AuditVerdict, CallEnvelope
from voiceguard.storage import (
    AuditFilter,
    AuditStats,
    AuditStore,
    PersistResult,
    StoredAuditRecord,
)


class AuditService:
    """Executes call normalization, policy auditing, and idempotent persistence."""

    def __init__(self, engine: AuditEngine, store: AuditStore) -> None:
        self._engine = engine
        self._store = store

    def submit_audit(self, envelope: CallEnvelope) -> PersistResult:
        """Audit a post-call envelope and persist its verdict idempotently."""

        outcome = self._engine.audit_envelope(envelope)
        return self._store.save_or_get(outcome.normalized_call, outcome.verdict)

    def get_verdict(
        self,
        call_id: str,
        policy_version: str | None = None,
    ) -> AuditVerdict | None:
        return self._store.get_verdict(call_id, policy_version)

    def get_record(
        self,
        call_id: str,
        policy_version: str | None = None,
    ) -> StoredAuditRecord | None:
        return self._store.get_record(call_id, policy_version)

    def list_verdicts(self, filters: AuditFilter | None = None) -> list[AuditVerdict]:
        return self._store.list_verdicts(filters)

    def get_stats(self) -> AuditStats:
        return self._store.get_stats()

    def schema_version(self) -> int:
        return self._store.schema_version()

    def close(self) -> None:
        self._engine.close()
        self._store.close()
