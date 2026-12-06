"""Integration tests for SQLite WAL persistence, idempotency, rollback, and redaction."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from voiceguard.engine import AuditEngine
from voiceguard.schemas import (
    AuditStatus,
    CallEnvelope,
    CallMetadata,
    CallType,
    Severity,
    SpeakerRole,
    TranscriptSegment,
)
from voiceguard.storage import (
    AuditFilter,
    PayloadConflictError,
    SqliteAuditStore,
    StorageError,
)
from voiceguard.storage.sqlite import LATEST_SCHEMA_VERSION


def _build_envelope(
    call_id: str,
    *,
    text: str = "Hello, how can I assist you?",
    call_type: CallType = CallType.CUSTOMER_SUPPORT,
) -> CallEnvelope:
    return CallEnvelope(
        call_id=call_id,
        metadata=CallMetadata(agent_id="agent-1", call_type=call_type, caller_verified=True),
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text=text,
            )
        ],
    )


def test_insert_retrieve_list_stats_wal_and_schema_version(tmp_path: Path) -> None:
    db_path = tmp_path / "voiceguard.db"
    store = SqliteAuditStore(db_path)
    engine = AuditEngine()
    try:
        assert store.journal_mode() == "wal"
        assert store.schema_version() == LATEST_SCHEMA_VERSION

        ok_outcome = engine.audit_envelope(_build_envelope("call-ok"))
        bad_outcome = engine.audit_envelope(
            _build_envelope("call-bad", text="I have processed your refund.")
        )

        res_ok = store.save_or_get(ok_outcome.normalized_call, ok_outcome.verdict)
        res_bad = store.save_or_get(bad_outcome.normalized_call, bad_outcome.verdict)

        assert res_ok.created is True and res_ok.replayed is False
        assert res_bad.created is True and res_bad.replayed is False

        fetched_verdict = store.get_verdict("call-bad", "synthetic-v1")
        assert fetched_verdict is not None
        assert fetched_verdict.status == AuditStatus.AUDITED_VIOLATION

        fetched_record = store.get_record("call-bad")
        assert fetched_record is not None
        assert fetched_record.call_id == "call-bad"
        assert fetched_record.normalized_call.segments[0].redacted_text == (
            "I have processed your refund."
        )

        violations = store.list_verdicts(AuditFilter(status=AuditStatus.AUDITED_VIOLATION))
        assert [v.call_id for v in violations] == ["call-bad"]

        critical = store.list_verdicts(AuditFilter(severity=Severity.CRITICAL))
        assert [v.call_id for v in critical] == ["call-bad"]

        stats = store.get_stats()
        assert stats.total_calls == 2
        assert stats.counts_by_status[AuditStatus.AUDITED_PASS.value] == 1
        assert stats.counts_by_status[AuditStatus.AUDITED_VIOLATION.value] == 1
        assert stats.total_findings == 1
    finally:
        engine.close()
        store.close()


def test_duplicate_replay_and_conflicting_payload_protection(tmp_path: Path) -> None:
    db_path = tmp_path / "voiceguard.db"
    store = SqliteAuditStore(db_path)
    engine = AuditEngine()
    try:
        original = engine.audit_envelope(
            _build_envelope("call-idem", text="I have processed your refund.")
        )
        first = store.save_or_get(original.normalized_call, original.verdict)
        assert first.created is True
        assert first.replayed is False

        # Exact replay returns stored verdict with replayed=True and creates no new rows.
        replay = store.save_or_get(original.normalized_call, original.verdict)
        assert replay.created is False
        assert replay.replayed is True
        assert replay.verdict.replayed is True
        assert replay.verdict.status == AuditStatus.AUDITED_VIOLATION
        assert store.get_stats().total_calls == 1

        # Different payload for same (call_id, policy_version) raises PayloadConflictError.
        mutated = engine.audit_envelope(
            _build_envelope("call-idem", text="Everything is fine, no refund needed.")
        )
        with pytest.raises(PayloadConflictError) as exc_info:
            store.save_or_get(mutated.normalized_call, mutated.verdict)
        assert exc_info.value.call_id == "call-idem"

        # Original stored record must remain intact and un-overwritten.
        persisted = store.get_verdict("call-idem", "synthetic-v1")
        assert persisted is not None
        assert persisted.payload_hash == original.verdict.payload_hash
        assert persisted.status == AuditStatus.AUDITED_VIOLATION
    finally:
        engine.close()
        store.close()


def test_transaction_rollback_leaves_zero_partial_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "rollback.db"
    store = SqliteAuditStore(db_path)
    engine = AuditEngine()
    try:
        # Inject an atomic SQLite trigger fault on audit_findings after call_audits insert.
        raw_conn = sqlite3.connect(db_path)
        try:
            raw_conn.execute(
                """
                CREATE TRIGGER fail_finding_insert
                BEFORE INSERT ON audit_findings
                BEGIN
                    SELECT RAISE(ABORT, 'simulated finding failure');
                END;
                """
            )
            raw_conn.commit()
        finally:
            raw_conn.close()

        violation = engine.audit_envelope(
            _build_envelope("call-rollback", text="I have processed your refund.")
        )
        with pytest.raises(StorageError):
            store.save_or_get(violation.normalized_call, violation.verdict)

        # Neither call_audits nor audit_findings may retain partial state.
        assert store.get_verdict("call-rollback") is None
        assert store.get_stats().total_calls == 0
    finally:
        engine.close()
        store.close()


def test_database_reopening_persists_records_and_schema_version(tmp_path: Path) -> None:
    db_path = tmp_path / "reopen.db"
    engine = AuditEngine()
    try:
        store1 = SqliteAuditStore(db_path)
        outcome = engine.audit_envelope(_build_envelope("call-reopen"))
        store1.save_or_get(outcome.normalized_call, outcome.verdict)
        store1.close()

        store2 = SqliteAuditStore(db_path)
        try:
            assert store2.schema_version() == LATEST_SCHEMA_VERSION
            assert store2.journal_mode() == "wal"
            verdict = store2.get_verdict("call-reopen")
            assert verdict is not None
            assert verdict.status == AuditStatus.AUDITED_PASS
            assert store2.get_stats().total_calls == 1
        finally:
            store2.close()
    finally:
        engine.close()


def test_raw_secrets_are_never_persisted_on_disk(tmp_path: Path) -> None:
    db_path = tmp_path / "secrets.db"
    raw_secret = "VGSEC-9988-TOPSECRET"
    store = SqliteAuditStore(db_path)
    engine = AuditEngine()
    try:
        outcome = engine.audit_envelope(
            _build_envelope("call-secret", text=f"Use secret token {raw_secret} now.")
        )
        store.save_or_get(outcome.normalized_call, outcome.verdict)
    finally:
        engine.close()
        store.close()

    raw_conn = sqlite3.connect(db_path)
    try:
        call_rows = raw_conn.execute(
            "SELECT normalized_call_json, verdict_json FROM call_audits"
        ).fetchall()
        finding_rows = raw_conn.execute("SELECT finding_json FROM audit_findings").fetchall()
        combined_dump = " ".join(str(cell) for row in (*call_rows, *finding_rows) for cell in row)
        assert raw_secret not in combined_dump
        assert "[REDACTED:SECRET_TOKEN]" in combined_dump
    finally:
        raw_conn.close()
