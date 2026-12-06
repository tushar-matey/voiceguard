"""Integration tests for the VoiceGuard FastAPI service, middleware, and lifecycle."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx

from voiceguard.api import create_app
from voiceguard.config import Settings
from voiceguard.engine import AuditEngine
from voiceguard.schemas import AuditStatus, CallEnvelope
from voiceguard.service import AuditService
from voiceguard.storage import SqliteAuditStore, StorageBusyError, StorageError


def _sample_payload(
    call_id: str = "call-api-1",
    *,
    text: str = "Hello, how can I help you today?",
    policy_version: str = "synthetic-v1",
) -> dict:
    return {
        "call_id": call_id,
        "policy_version": policy_version,
        "metadata": {
            "agent_id": "agent-api",
            "call_type": "customer_support",
            "caller_verified": True,
        },
        "transcript": [
            {
                "segment_id": "seg-0",
                "sequence_no": 0,
                "speaker": "AGENT",
                "text": text,
            }
        ],
        "tool_events": [],
    }


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = {
        "db_path": str(tmp_path / "api_test.db"),
        "busy_timeout_ms": 2_000,
        "max_request_bytes": 32_768,
        "max_concurrent_audits": 8,
        "backpressure_timeout_ms": 50,
        "semantic_timeout_seconds": 1.0,
        "host": "127.0.0.1",
        "port": 8000,
        "log_level": "INFO",
    }
    defaults.update(overrides)
    return Settings(**defaults)


@asynccontextmanager
async def _asgi_client(app) -> AsyncIterator[httpx.AsyncClient]:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1",
        ) as client:
            yield client


def _run_with_client(
    app,
    fn: Callable[[httpx.AsyncClient], Coroutine[Any, Any, Any]],
) -> Any:
    async def _runner() -> Any:
        async with _asgi_client(app) as client:
            return await fn(client)

    return asyncio.run(_runner())


def test_submit_retrieve_list_stats_health_and_openapi(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))

    async def _scenario(client: httpx.AsyncClient) -> None:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["journal_mode"] == "wal"
        assert "X-Request-ID" in health.headers

        # OpenAPI documentation available offline.
        openapi = await client.get("/openapi.json")
        assert openapi.status_code == 200
        assert "/v1/audits" in openapi.json()["paths"]

        # Create clean audit -> 201 Created.
        r1 = await client.post("/v1/audits", json=_sample_payload("call-pass"))
        assert r1.status_code == 201
        assert r1.json()["status"] == AuditStatus.AUDITED_PASS.value
        assert r1.json()["replayed"] is False

        # Create violation audit -> 201 Created.
        r2 = await client.post(
            "/v1/audits",
            json=_sample_payload("call-viol", text="I have processed your refund."),
        )
        assert r2.status_code == 201
        assert r2.json()["status"] == AuditStatus.AUDITED_VIOLATION.value

        # Retrieve verdict & redacted record & filtered list.
        get_v = await client.get("/v1/audits/call-viol")
        assert get_v.status_code == 200
        assert get_v.json()["findings"][0]["rule_id"] == "SYN-002"

        get_rec = await client.get("/v1/audits/call-viol/record")
        assert get_rec.status_code == 200
        assert get_rec.json()["normalized_call"]["call_id"] == "call-viol"

        missing = await client.get("/v1/audits/non-existent")
        assert missing.status_code == 404
        assert missing.json()["error"] == "HTTP_ERROR"

        listed = await client.get("/v1/audits", params={"status": "AUDITED_VIOLATION"})
        assert listed.status_code == 200
        assert listed.json()["count"] == 1
        assert listed.json()["items"][0]["call_id"] == "call-viol"

        stats = await client.get("/v1/stats")
        assert stats.status_code == 200
        assert stats.json()["total_calls"] == 2
        assert stats.json()["total_findings"] == 1

    _run_with_client(app, _scenario)


def test_duplicate_replay_and_conflict_responses(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))

    async def _scenario(client: httpx.AsyncClient) -> None:
        payload = _sample_payload("call-replay", text="I have processed your refund.")
        first = await client.post("/v1/audits", json=payload)
        assert first.status_code == 201
        assert first.json()["replayed"] is False

        replay = await client.post("/v1/audits", json=payload)
        assert replay.status_code == 200
        assert replay.json()["replayed"] is True
        assert replay.json()["status"] == AuditStatus.AUDITED_VIOLATION.value

        mutated = _sample_payload("call-replay", text="Different transcript.")
        conflict = await client.post("/v1/audits", json=mutated)
        assert conflict.status_code == 409
        assert conflict.json()["error"] == "PAYLOAD_CONFLICT"

    _run_with_client(app, _scenario)


def test_invalid_payloads_and_unsupported_policy_version(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))

    async def _scenario(client: httpx.AsyncClient) -> None:
        bad_payload = _sample_payload("call-bad")
        bad_payload["unexpected_key"] = "VGSEC-SHOULD-NOT-ECHO"
        r1 = await client.post("/v1/audits", json=bad_payload)
        assert r1.status_code == 422
        body = r1.json()
        assert body["error"] == "VALIDATION_ERROR"
        assert "VGSEC-SHOULD-NOT-ECHO" not in json.dumps(body)

        bad_policy = _sample_payload("call-bad-pol", policy_version="unknown-v9")
        r2 = await client.post("/v1/audits", json=bad_policy)
        assert r2.status_code == 422
        assert r2.json()["error"] == "UNSUPPORTED_POLICY_VERSION"

        malformed_json = await client.post(
            "/v1/audits",
            content=b"{not valid json",
            headers={"content-type": "application/json"},
        )
        assert malformed_json.status_code == 422

    _run_with_client(app, _scenario)


def test_oversized_request_rejected_with_413(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path, max_request_bytes=512))

    async def _scenario(client: httpx.AsyncClient) -> None:
        big_payload = _sample_payload("call-big", text="A" * 1000)
        res = await client.post("/v1/audits", json=big_payload)
        assert res.status_code == 413
        assert res.json()["error"] == "PAYLOAD_TOO_LARGE"

        # Also test streaming/chunked body without Content-Length header.
        raw_bytes = json.dumps(big_payload).encode("utf-8")

        async def _chunked() -> AsyncIterator[bytes]:
            yield raw_bytes[:300]
            yield raw_bytes[300:]

        res_stream = await client.post(
            "/v1/audits",
            content=_chunked(),
            headers={"content-type": "application/json"},
        )
        assert res_stream.status_code == 413
        assert res_stream.json()["error"] == "PAYLOAD_TOO_LARGE"

    _run_with_client(app, _scenario)


def test_concurrent_http_submissions_preserve_idempotency(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path, max_concurrent_audits=16))

    async def _scenario(client: httpx.AsyncClient) -> None:
        dup_payload = _sample_payload("call-http-race")
        tasks = [client.post("/v1/audits", json=dup_payload) for _ in range(10)]
        responses = await asyncio.gather(*tasks)
        statuses = [r.status_code for r in responses]
        assert statuses.count(201) == 1
        assert statuses.count(200) == 9
        assert sum(1 for r in responses if r.json()["replayed"]) == 9

    _run_with_client(app, _scenario)


def test_overload_backpressure_returns_503_with_retry_after(tmp_path: Path) -> None:
    store = SqliteAuditStore(tmp_path / "overload.db")
    engine = AuditEngine(semantic_timeout_seconds=None)
    entered = threading.Event()
    release = threading.Event()

    class _SlowService(AuditService):
        def submit_audit(self, envelope: CallEnvelope):
            if envelope.call_id == "call-slow":
                entered.set()
                release.wait(timeout=3.0)
            return super().submit_audit(envelope)

    slow_service = _SlowService(engine=engine, store=store)
    app = create_app(
        _make_settings(
            tmp_path,
            max_concurrent_audits=1,
            backpressure_timeout_ms=0,
        ),
        audit_service=slow_service,
    )

    async def _scenario(client: httpx.AsyncClient) -> None:
        slow_task = asyncio.create_task(
            client.post("/v1/audits", json=_sample_payload("call-slow"))
        )
        while not entered.is_set():
            await asyncio.sleep(0.01)

        rejected_resp = await client.post(
            "/v1/audits", json=_sample_payload("call-fast-rejected")
        )
        release.set()
        slow_resp = await slow_task

        assert slow_resp.status_code == 201
        assert rejected_resp.status_code == 503
        assert rejected_resp.headers.get("retry-after") == "1"

    try:
        _run_with_client(app, _scenario)
    finally:
        slow_service.close()


def test_structured_json_logs_never_expose_raw_secrets_or_transcripts(
    tmp_path: Path,
) -> None:
    app = create_app(_make_settings(tmp_path))
    vg_logger = logging.getLogger("voiceguard")
    captured_lines: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            formatter = vg_logger.handlers[0].formatter
            assert formatter is not None
            captured_lines.append(formatter.format(record))

    handler = _CaptureHandler()
    vg_logger.addHandler(handler)
    raw_secret = "VGSEC-LOG-SECRET-7777"
    raw_transcript = f"Unique phrase DO_NOT_LOG_THIS with token {raw_secret}."

    async def _scenario(client: httpx.AsyncClient) -> None:
        await client.post(
            "/v1/audits",
            json=_sample_payload("call-log-check", text=raw_transcript),
            headers={"X-Request-ID": "req-abc-123"},
        )
        bad = _sample_payload("call-log-bad", text=raw_transcript)
        bad["extra_field"] = "SECRET-VALIDATION-INPUT-8888"
        await client.post("/v1/audits", json=bad)

    try:
        _run_with_client(app, _scenario)
    finally:
        vg_logger.removeHandler(handler)

    assert len(captured_lines) >= 2
    parsed = [json.loads(line) for line in captured_lines]
    combined_logs = "\n".join(captured_lines)

    assert any(entry.get("request_id") == "req-abc-123" for entry in parsed)
    assert raw_secret not in combined_logs
    assert "DO_NOT_LOG_THIS" not in combined_logs
    assert "SECRET-VALIDATION-INPUT-8888" not in combined_logs


def test_api_error_mapping_and_lifespan_closes_database(tmp_path: Path) -> None:
    db_path = tmp_path / "lifecycle.db"

    class _FaultService(AuditService):
        def __init__(self, mode: str) -> None:
            self._mode = mode

        def submit_audit(self, envelope: CallEnvelope):
            if self._mode == "busy":
                raise StorageBusyError("busy timeout")
            if self._mode == "storage":
                raise StorageError("disk error")
            raise RuntimeError("boom")

        def close(self) -> None:
            return None

    for mode, expected_code in (("busy", 503), ("storage", 500), ("boom", 500)):
        app = create_app(_make_settings(tmp_path), audit_service=_FaultService(mode))

        async def _check_err(
            client: httpx.AsyncClient,
            m: str = mode,
            exp: int = expected_code,
        ) -> None:
            res = await client.post("/v1/audits", json=_sample_payload(f"call-{m}"))
            assert res.status_code == exp

        _run_with_client(app, _check_err)

    # Verify lifespan closes the real SqliteAuditStore cleanly on exit.
    real_app = create_app(_make_settings(tmp_path, db_path=str(db_path)))

    async def _submit_real(client: httpx.AsyncClient) -> None:
        r = await client.post("/v1/audits", json=_sample_payload("call-life-1"))
        assert r.status_code == 201
        assert real_app.state.sqlite_store is not None

    _run_with_client(real_app, _submit_real)
    time.sleep(0.01)

    reopened = SqliteAuditStore(db_path)
    try:
        assert reopened.get_verdict("call-life-1") is not None
    finally:
        reopened.close()
