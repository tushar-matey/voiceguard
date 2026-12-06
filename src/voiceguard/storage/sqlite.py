"""SQLite (WAL mode) implementation of AuditStore with schema migrations.

Concurrency & migration notes:
- Uses `isolation_level=None` with explicit `BEGIN IMMEDIATE` on write transactions so
  SQLite acquires write locks upfront instead of upgrading mid-transaction (which would
  bypass `busy_timeout` with an immediate SQLITE_BUSY deadlock).
- Enforces `UNIQUE(call_id, policy_version)` and detects payload-hash mismatches.
- Known SQLite limitation: single-writer-at-a-time per database file. For multi-node or
  high-concurrency write scaling (e.g., 10x scale), implement `PostgresAuditStore`
  against `AuditStore` using `INSERT ... ON CONFLICT (call_id, policy_version) DO NOTHING`.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

from voiceguard.schemas.audit import AuditStatus, AuditVerdict
from voiceguard.schemas.call_record import NormalizedCall
from voiceguard.storage.base import (
    AuditFilter,
    AuditStats,
    PayloadConflictError,
    PersistResult,
    StorageBusyError,
    StorageError,
    StoredAuditRecord,
)

LATEST_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class _Migration:
    version: int
    description: str
    statements: tuple[str, ...]


_MIGRATIONS: tuple[_Migration, ...] = (
    _Migration(
        version=1,
        description="Initial call_audits and audit_findings tables with unique call/policy key",
        statements=(
            """
            CREATE TABLE IF NOT EXISTS call_audits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                call_id TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                call_type TEXT NOT NULL,
                status TEXT NOT NULL,
                highest_severity TEXT,
                risk_score INTEGER NOT NULL,
                redaction_count INTEGER NOT NULL,
                finding_count INTEGER NOT NULL,
                normalized_call_json TEXT NOT NULL,
                verdict_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(call_id, policy_version)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS audit_findings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                audit_id INTEGER NOT NULL REFERENCES call_audits(id) ON DELETE CASCADE,
                rule_id TEXT NOT NULL,
                source TEXT NOT NULL,
                severity TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                evaluator_version TEXT NOT NULL,
                finding_json TEXT NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_call_audits_status ON call_audits(status)",
            "CREATE INDEX IF NOT EXISTS idx_call_audits_severity ON call_audits(highest_severity)",
            "CREATE INDEX IF NOT EXISTS idx_call_audits_call_type ON call_audits(call_type)",
            "CREATE INDEX IF NOT EXISTS idx_call_audits_agent_id ON call_audits(agent_id)",
            "CREATE INDEX IF NOT EXISTS idx_call_audits_created ON call_audits(created_at DESC)",
            "CREATE INDEX IF NOT EXISTS idx_audit_findings_audit ON audit_findings(audit_id)",
            "CREATE INDEX IF NOT EXISTS idx_audit_findings_rule ON audit_findings(rule_id)",
        ),
    ),
)


def _is_busy_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


class SqliteAuditStore:
    """Thread-safe, transactional SQLite WAL store implementing AuditStore."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        busy_timeout_ms: int = 5_000,
        synchronous: str = "NORMAL",
    ) -> None:
        if busy_timeout_ms < 0:
            raise ValueError("busy_timeout_ms must be non-negative")
        sync_mode = synchronous.upper()
        if sync_mode not in {"OFF", "NORMAL", "FULL", "EXTRA"}:
            raise ValueError(f"Unsupported SQLite synchronous mode: {synchronous!r}")

        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

        self._busy_timeout_ms = busy_timeout_ms
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self._db_path,
            timeout=busy_timeout_ms / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas(sync_mode)
        self._apply_migrations()

    def _configure_pragmas(self, sync_mode: str) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms}")
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute(f"PRAGMA synchronous = {sync_mode}")

    def _apply_migrations(self) -> None:
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        version INTEGER PRIMARY KEY,
                        applied_at TEXT NOT NULL,
                        description TEXT NOT NULL
                    )
                    """
                )
                rows = self._conn.execute(
                    "SELECT version FROM schema_migrations"
                ).fetchall()
                applied = {int(row["version"]) for row in rows}

                now_iso = datetime.now(timezone.utc).isoformat()
                for migration in _MIGRATIONS:
                    if migration.version in applied:
                        continue
                    for stmt in migration.statements:
                        self._conn.execute(stmt)
                    self._conn.execute(
                        "INSERT INTO schema_migrations (version, applied_at, description) "
                        "VALUES (?, ?, ?)",
                        (migration.version, now_iso, migration.description),
                    )
                    self._conn.execute(f"PRAGMA user_version = {migration.version}")

                self._conn.execute("COMMIT")
            except sqlite3.OperationalError as exc:
                self._safe_rollback()
                if _is_busy_error(exc):
                    raise StorageBusyError(f"Database busy during migration: {exc}") from exc
                raise StorageError(f"Database error during migration: {exc}") from exc
            except Exception as exc:
                self._safe_rollback()
                raise StorageError(f"Failed to apply schema migrations: {exc}") from exc

    def _safe_rollback(self) -> None:
        if self._conn.in_transaction:
            self._conn.execute("ROLLBACK")

    def schema_version(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS ver FROM schema_migrations"
            ).fetchone()
            return int(row["ver"]) if row is not None else 0

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row is not None else ""

    def save_or_get(
        self,
        normalized_call: NormalizedCall,
        verdict: AuditVerdict,
    ) -> PersistResult:
        if normalized_call.call_id != verdict.call_id:
            raise ValueError("normalized_call.call_id must match verdict.call_id")
        if normalized_call.policy_version != verdict.policy_version:
            raise ValueError("normalized_call.policy_version must match verdict.policy_version")
        if normalized_call.payload_hash != verdict.payload_hash:
            raise ValueError("normalized_call.payload_hash must match verdict.payload_hash")

        now_iso = datetime.now(timezone.utc).isoformat()
        clean_verdict = verdict.model_copy(update={"replayed": False})
        verdict_json = clean_verdict.model_dump_json()
        normalized_json = normalized_call.model_dump_json()

        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                existing = self._conn.execute(
                    """
                    SELECT payload_hash, verdict_json
                    FROM call_audits
                    WHERE call_id = ? AND policy_version = ?
                    """,
                    (verdict.call_id, verdict.policy_version),
                ).fetchone()

                if existing is not None:
                    existing_hash = str(existing["payload_hash"])
                    if existing_hash != verdict.payload_hash:
                        self._safe_rollback()
                        raise PayloadConflictError(
                            call_id=verdict.call_id,
                            policy_version=verdict.policy_version,
                            existing_hash=existing_hash,
                            incoming_hash=verdict.payload_hash,
                        )
                    stored_verdict = AuditVerdict.model_validate_json(
                        str(existing["verdict_json"])
                    ).model_copy(update={"replayed": True})
                    self._safe_rollback()
                    return PersistResult(
                        verdict=stored_verdict,
                        created=False,
                        replayed=True,
                    )

                cursor = self._conn.execute(
                    """
                    INSERT INTO call_audits (
                        call_id,
                        policy_version,
                        payload_hash,
                        agent_id,
                        call_type,
                        status,
                        highest_severity,
                        risk_score,
                        redaction_count,
                        finding_count,
                        normalized_call_json,
                        verdict_json,
                        created_at,
                        updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        verdict.call_id,
                        verdict.policy_version,
                        verdict.payload_hash,
                        normalized_call.metadata.agent_id,
                        normalized_call.metadata.call_type.value,
                        clean_verdict.status.value,
                        clean_verdict.highest_severity.value
                        if clean_verdict.highest_severity is not None
                        else None,
                        clean_verdict.risk_score,
                        clean_verdict.redaction_count,
                        len(clean_verdict.findings),
                        normalized_json,
                        verdict_json,
                        now_iso,
                        now_iso,
                    ),
                )
                audit_id = cursor.lastrowid
                if audit_id is None:
                    raise StorageError("INSERT into call_audits did not yield lastrowid")

                for finding in clean_verdict.findings:
                    self._conn.execute(
                        """
                        INSERT INTO audit_findings (
                            audit_id,
                            rule_id,
                            source,
                            severity,
                            policy_version,
                            evaluator_version,
                            finding_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            audit_id,
                            finding.rule_id,
                            finding.source.value,
                            finding.severity.value,
                            finding.policy_version,
                            finding.evaluator_version,
                            finding.model_dump_json(),
                        ),
                    )

                self._conn.execute("COMMIT")
                return PersistResult(
                    verdict=clean_verdict,
                    created=True,
                    replayed=False,
                )
            except PayloadConflictError:
                raise
            except sqlite3.OperationalError as exc:
                self._safe_rollback()
                if _is_busy_error(exc):
                    raise StorageBusyError(f"SQLite write lock timeout: {exc}") from exc
                raise StorageError(f"SQLite operational error: {exc}") from exc
            except sqlite3.Error as exc:
                self._safe_rollback()
                raise StorageError(f"SQLite persistence failure: {exc}") from exc
            except Exception:
                self._safe_rollback()
                raise

    def get_verdict(
        self,
        call_id: str,
        policy_version: str | None = None,
    ) -> AuditVerdict | None:
        with self._lock:
            row = self._select_audit_row(call_id=call_id, policy_version=policy_version)
            if row is None:
                return None
            return AuditVerdict.model_validate_json(str(row["verdict_json"]))

    def get_record(
        self,
        call_id: str,
        policy_version: str | None = None,
    ) -> StoredAuditRecord | None:
        with self._lock:
            row = self._select_audit_row(call_id=call_id, policy_version=policy_version)
            if row is None:
                return None
            return StoredAuditRecord(
                call_id=str(row["call_id"]),
                policy_version=str(row["policy_version"]),
                payload_hash=str(row["payload_hash"]),
                normalized_call=NormalizedCall.model_validate_json(
                    str(row["normalized_call_json"])
                ),
                verdict=AuditVerdict.model_validate_json(str(row["verdict_json"])),
                created_at_utc=datetime.fromisoformat(str(row["created_at"])),
                updated_at_utc=datetime.fromisoformat(str(row["updated_at"])),
            )

    def _select_audit_row(
        self,
        *,
        call_id: str,
        policy_version: str | None,
    ) -> sqlite3.Row | None:
        if policy_version is not None:
            return cast(
                sqlite3.Row | None,
                self._conn.execute(
                    """
                    SELECT * FROM call_audits
                    WHERE call_id = ? AND policy_version = ?
                    """,
                    (call_id, policy_version),
                ).fetchone(),
            )
        return cast(
            sqlite3.Row | None,
            self._conn.execute(
                """
                SELECT * FROM call_audits
                WHERE call_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (call_id,),
            ).fetchone(),
        )

    def list_verdicts(self, filters: AuditFilter | None = None) -> list[AuditVerdict]:
        flt = filters or AuditFilter()
        limit = max(1, min(flt.limit, 500))
        offset = max(0, flt.offset)

        clauses: list[str] = []
        params: list[object] = []
        if flt.status is not None:
            clauses.append("status = ?")
            params.append(flt.status.value)
        if flt.severity is not None:
            clauses.append("highest_severity = ?")
            params.append(flt.severity.value)
        if flt.call_type is not None:
            clauses.append("call_type = ?")
            params.append(flt.call_type.value)
        if flt.agent_id is not None:
            clauses.append("agent_id = ?")
            params.append(flt.agent_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = (
            f"SELECT verdict_json FROM call_audits {where_sql} "
            "ORDER BY id DESC LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])

        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
            return [AuditVerdict.model_validate_json(str(r["verdict_json"])) for r in rows]

    def get_stats(self) -> AuditStats:
        with self._lock:
            totals_row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_calls,
                    COALESCE(SUM(finding_count), 0) AS total_findings,
                    COALESCE(SUM(redaction_count), 0) AS total_redactions
                FROM call_audits
                """
            ).fetchone()
            grouped_rows = self._conn.execute(
                """
                SELECT status, COUNT(*) AS cnt
                FROM call_audits
                GROUP BY status
                """
            ).fetchall()

        counts_by_status = {status.value: 0 for status in AuditStatus}
        for row in grouped_rows:
            counts_by_status[str(row["status"])] = int(row["cnt"])

        return AuditStats(
            total_calls=int(totals_row["total_calls"]) if totals_row is not None else 0,
            counts_by_status=counts_by_status,
            total_findings=int(totals_row["total_findings"]) if totals_row is not None else 0,
            total_redactions=int(totals_row["total_redactions"]) if totals_row is not None else 0,
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
