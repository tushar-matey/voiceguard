"""Concurrency and SQLite busy-timeout invariant tests."""

from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from voiceguard.engine import AuditEngine
from voiceguard.schemas import (
    CallEnvelope,
    CallMetadata,
    SpeakerRole,
    TranscriptSegment,
)
from voiceguard.storage import PersistResult, SqliteAuditStore, StorageBusyError


def _make_outcome(engine: AuditEngine, call_id: str, text: str = "Hello, verified caller."):
    return engine.audit_envelope(
        CallEnvelope(
            call_id=call_id,
            metadata=CallMetadata(agent_id="agent-1", caller_verified=True),
            transcript=[
                TranscriptSegment(sequence_no=0, speaker=SpeakerRole.AGENT, text=text)
            ],
        )
    )


def test_invariant_concurrent_duplicate_submissions_across_independent_connections(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "concurrent_dup.db"
    # Initialize schema first cleanly.
    init_store = SqliteAuditStore(db_path)
    init_store.close()

    engine = AuditEngine(semantic_timeout_seconds=None)
    outcome = _make_outcome(engine, "call-race-dup")
    engine.close()

    workers = 16
    barrier = threading.Barrier(workers)

    def _submit() -> PersistResult:
        store = SqliteAuditStore(db_path, busy_timeout_ms=5_000)
        try:
            barrier.wait(timeout=5.0)
            return store.save_or_get(outcome.normalized_call, outcome.verdict)
        finally:
            store.close()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda _: _submit(), range(workers)))

    created_count = sum(1 for r in results if r.created)
    replayed_count = sum(1 for r in results if r.replayed)
    assert created_count == 1
    assert replayed_count == workers - 1

    verify_store = SqliteAuditStore(db_path)
    try:
        assert verify_store.get_stats().total_calls == 1
    finally:
        verify_store.close()


def test_concurrent_distinct_writes_across_multiple_connections(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent_distinct.db"
    init_store = SqliteAuditStore(db_path)
    init_store.close()

    engine = AuditEngine(semantic_timeout_seconds=None)
    total_calls = 60
    outcomes = [_make_outcome(engine, f"call-conc-{i}") for i in range(total_calls)]
    engine.close()

    def _write_slice(batch) -> list[PersistResult]:
        store = SqliteAuditStore(db_path, busy_timeout_ms=5_000)
        try:
            return [store.save_or_get(o.normalized_call, o.verdict) for o in batch]
        finally:
            store.close()

    batches = [outcomes[i::6] for i in range(6)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        nested = list(pool.map(_write_slice, batches))

    flat = [item for sub in nested for item in sub]
    assert len(flat) == total_calls
    assert all(r.created for r in flat)

    verify_store = SqliteAuditStore(db_path)
    try:
        assert verify_store.get_stats().total_calls == total_calls
    finally:
        verify_store.close()


def test_sqlite_busy_timeout_raises_on_short_timeout_and_succeeds_when_lock_releases(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "busy.db"
    short_store = SqliteAuditStore(db_path, busy_timeout_ms=50)
    long_store = SqliteAuditStore(db_path, busy_timeout_ms=3_000)
    engine = AuditEngine(semantic_timeout_seconds=None)

    try:
        outcome_a = _make_outcome(engine, "call-busy-timeout")
        outcome_b = _make_outcome(engine, "call-busy-wait")

        # Hold an exclusive write lock on a separate SQLite connection.
        locker = sqlite3.connect(db_path, isolation_level=None)
        locker.execute("BEGIN IMMEDIATE")
        try:
            with pytest.raises(StorageBusyError):
                short_store.save_or_get(outcome_a.normalized_call, outcome_a.verdict)
        finally:
            locker.execute("ROLLBACK")
            locker.close()

        assert long_store.get_verdict("call-busy-timeout") is None

        # Now hold the lock briefly on a background thread and release after 150ms.
        lock_acquired = threading.Event()

        def _hold_briefly() -> None:
            conn = sqlite3.connect(db_path, isolation_level=None)
            try:
                conn.execute("BEGIN IMMEDIATE")
                lock_acquired.set()
                time.sleep(0.15)
                conn.execute("COMMIT")
            finally:
                conn.close()

        t = threading.Thread(target=_hold_briefly, daemon=True)
        t.start()
        assert lock_acquired.wait(timeout=2.0)

        res = long_store.save_or_get(outcome_b.normalized_call, outcome_b.verdict)
        t.join(timeout=2.0)
        assert res.created is True
        assert long_store.get_verdict("call-busy-wait") is not None
    finally:
        engine.close()
        short_store.close()
        long_store.close()
