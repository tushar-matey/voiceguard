"""FastAPI application factory, lifespan hooks, and HTTP endpoints."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import anyio
from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from voiceguard import __version__
from voiceguard.api.middleware import (
    ConcurrencyGate,
    MaxBodySizeMiddleware,
    OverloadError,
    RequestContextMiddleware,
)
from voiceguard.api.schemas import (
    AuditListResponse,
    AuditStatsResponse,
    ErrorResponse,
    HealthResponse,
    StoredRecordResponse,
    ValidationIssue,
)
from voiceguard.config import Settings
from voiceguard.engine import AuditEngine
from voiceguard.logging_utils import configure_logging, request_id_var, sanitize_log_value
from voiceguard.policies import UnsupportedPolicyVersionError
from voiceguard.schemas import AuditStatus, AuditVerdict, CallEnvelope, CallType, Severity
from voiceguard.service import AuditService
from voiceguard.storage import (
    AuditFilter,
    PayloadConflictError,
    SqliteAuditStore,
    StorageBusyError,
    StorageError,
)

_LOGGER = logging.getLogger("voiceguard.api")


def _error_response(
    *,
    status_code: int,
    error: str,
    message: str,
    details: list[ValidationIssue] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error=error,
        message=str(sanitize_log_value(message)),
        request_id=request_id_var.get(),
        details=details or [],
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(mode="json"),
        headers=headers,
    )


def create_app(
    settings: Settings | None = None,
    *,
    audit_service: AuditService | None = None,
) -> FastAPI:
    """Create a configured VoiceGuard FastAPI application with bounded resources."""

    cfg = settings or Settings.from_env()
    configure_logging(cfg.log_level)
    owns_service = audit_service is None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store: SqliteAuditStore | None = None
        service = audit_service
        if service is None:
            store = SqliteAuditStore(
                cfg.db_path,
                busy_timeout_ms=cfg.busy_timeout_ms,
            )
            engine = AuditEngine(
                semantic_timeout_seconds=cfg.semantic_timeout_seconds,
            )
            service = AuditService(engine=engine, store=store)

        app.state.settings = cfg
        app.state.audit_service = service
        app.state.sqlite_store = store
        app.state.concurrency_gate = ConcurrencyGate(
            max_concurrent=cfg.max_concurrent_audits,
            backpressure_timeout_ms=cfg.backpressure_timeout_ms,
        )
        _LOGGER.info(
            "voiceguard_started",
            extra={"active_audits": 0, "rejected_audits": 0},
        )
        try:
            yield
        finally:
            if owns_service:
                service.close()
            _LOGGER.info("voiceguard_stopped")

    app = FastAPI(
        title="VoiceGuard Audit API",
        version=__version__,
        description=(
            "Offline-reproducible safety auditing and invariant verification for "
            "autonomous voice-agent post-call envelopes (Problem Statement 4)."
        ),
        lifespan=lifespan,
    )

    # Inner middleware runs after outer RequestContextMiddleware.
    app.add_middleware(MaxBodySizeMiddleware, max_bytes=cfg.max_request_bytes)
    app.add_middleware(RequestContextMiddleware)

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        # Never include raw user input values in error responses or logs.
        issues = [
            ValidationIssue(
                location=[str(part) for part in err.get("loc", ())],
                message=str(sanitize_log_value(str(err.get("msg", "Invalid value")))),
                error_type=str(err.get("type", "validation_error")),
            )
            for err in exc.errors()
        ]
        _LOGGER.warning(
            "request_validation_failed",
            extra={"error_code": "VALIDATION_ERROR"},
        )
        return _error_response(
            status_code=422,
            error="VALIDATION_ERROR",
            message="Call audit payload failed schema validation.",
            details=issues,
        )

    @app.exception_handler(UnsupportedPolicyVersionError)
    async def _unsupported_policy_handler(
        _request: Request,
        exc: UnsupportedPolicyVersionError,
    ) -> JSONResponse:
        _LOGGER.warning(
            "unsupported_policy_version",
            extra={"error_code": "UNSUPPORTED_POLICY_VERSION"},
        )
        return _error_response(
            status_code=422,
            error="UNSUPPORTED_POLICY_VERSION",
            message=str(exc),
        )

    @app.exception_handler(PayloadConflictError)
    async def _payload_conflict_handler(
        _request: Request,
        exc: PayloadConflictError,
    ) -> JSONResponse:
        _LOGGER.warning(
            "payload_conflict",
            extra={
                "error_code": "PAYLOAD_CONFLICT",
                "call_id": exc.call_id,
                "policy_version": exc.policy_version,
            },
        )
        return _error_response(
            status_code=status.HTTP_409_CONFLICT,
            error="PAYLOAD_CONFLICT",
            message=str(exc),
        )

    @app.exception_handler(OverloadError)
    async def _overload_handler(
        _request: Request,
        _exc: OverloadError,
    ) -> JSONResponse:
        gate: ConcurrencyGate = app.state.concurrency_gate
        _LOGGER.warning(
            "audit_overloaded",
            extra={
                "error_code": "SERVICE_OVERLOADED",
                "active_audits": gate.active,
                "rejected_audits": gate.rejected,
            },
        )
        return _error_response(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error="SERVICE_OVERLOADED",
            message="Audit service is temporarily at concurrency capacity; retry shortly.",
            headers={"Retry-After": "1"},
        )

    @app.exception_handler(StorageBusyError)
    async def _storage_busy_handler(
        _request: Request,
        _exc: StorageBusyError,
    ) -> JSONResponse:
        _LOGGER.warning(
            "storage_busy",
            extra={"error_code": "STORAGE_BUSY"},
        )
        return _error_response(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error="STORAGE_BUSY",
            message="Persistence write lock timed out; request is safe to retry.",
            headers={"Retry-After": "1"},
        )

    @app.exception_handler(StorageError)
    async def _storage_error_handler(
        _request: Request,
        exc: StorageError,
    ) -> JSONResponse:
        _LOGGER.error(
            "storage_error",
            extra={"error_code": "STORAGE_ERROR", "exc_type": type(exc).__name__},
        )
        return _error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error="STORAGE_ERROR",
            message="Internal persistence error while processing audit.",
        )

    @app.exception_handler(HTTPException)
    async def _http_exception_handler(
        _request: Request,
        exc: HTTPException,
    ) -> JSONResponse:
        return _error_response(
            status_code=exc.status_code,
            error="HTTP_ERROR",
            message=str(exc.detail),
        )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        _LOGGER.error(
            "unhandled_internal_error",
            extra={"error_code": "INTERNAL_ERROR", "exc_type": type(exc).__name__},
        )
        return _error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error="INTERNAL_ERROR",
            message="Unexpected internal error while processing request.",
        )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request) -> HealthResponse:
        service: AuditService = request.app.state.audit_service
        gate: ConcurrencyGate = request.app.state.concurrency_gate
        store: SqliteAuditStore | None = request.app.state.sqlite_store
        stats = await anyio.to_thread.run_sync(service.get_stats)
        schema_ver = await anyio.to_thread.run_sync(service.schema_version)
        journal = store.journal_mode() if store is not None else None
        return HealthResponse(
            status="ok",
            schema_version=schema_ver,
            journal_mode=journal,
            active_audits=gate.active,
            max_concurrent_audits=gate.max_concurrent,
            total_calls=stats.total_calls,
        )

    @app.post(
        "/v1/audits",
        response_model=AuditVerdict,
        status_code=status.HTTP_201_CREATED,
        tags=["audits"],
    )
    async def submit_audit(
        envelope: CallEnvelope,
        request: Request,
        response: Response,
    ) -> AuditVerdict:
        service: AuditService = request.app.state.audit_service
        gate: ConcurrencyGate = request.app.state.concurrency_gate

        async with gate.slot():
            result = await anyio.to_thread.run_sync(service.submit_audit, envelope)

        if result.replayed:
            response.status_code = status.HTTP_200_OK

        _LOGGER.info(
            "audit_processed",
            extra={
                "call_id": result.verdict.call_id,
                "policy_version": result.verdict.policy_version,
                "audit_status": result.verdict.status.value,
                "risk_score": result.verdict.risk_score,
                "replayed": result.replayed,
            },
        )
        return result.verdict

    @app.get("/v1/audits/{call_id}", response_model=AuditVerdict, tags=["audits"])
    async def get_audit_verdict(
        call_id: str,
        request: Request,
        policy_version: str | None = Query(default=None),
    ) -> AuditVerdict:
        service: AuditService = request.app.state.audit_service
        verdict = await anyio.to_thread.run_sync(
            service.get_verdict, call_id, policy_version
        )
        if verdict is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No audit found for call_id={call_id!r}",
            )
        return verdict

    @app.get(
        "/v1/audits/{call_id}/record",
        response_model=StoredRecordResponse,
        tags=["audits"],
    )
    async def get_audit_record(
        call_id: str,
        request: Request,
        policy_version: str | None = Query(default=None),
    ) -> StoredRecordResponse:
        service: AuditService = request.app.state.audit_service
        record = await anyio.to_thread.run_sync(
            service.get_record, call_id, policy_version
        )
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No audit record found for call_id={call_id!r}",
            )
        return StoredRecordResponse(
            call_id=record.call_id,
            policy_version=record.policy_version,
            payload_hash=record.payload_hash,
            normalized_call=record.normalized_call,
            verdict=record.verdict,
            created_at_utc=record.created_at_utc,
            updated_at_utc=record.updated_at_utc,
        )

    @app.get("/v1/audits", response_model=AuditListResponse, tags=["audits"])
    async def list_audits(
        request: Request,
        audit_status: Annotated[AuditStatus | None, Query(alias="status")] = None,
        severity: Annotated[Severity | None, Query()] = None,
        call_type: Annotated[CallType | None, Query()] = None,
        agent_id: Annotated[str | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> AuditListResponse:
        service: AuditService = request.app.state.audit_service
        filters = AuditFilter(
            status=audit_status,
            severity=severity,
            call_type=call_type,
            agent_id=agent_id,
            limit=limit,
            offset=offset,
        )
        items = await anyio.to_thread.run_sync(service.list_verdicts, filters)
        return AuditListResponse(items=items, count=len(items))

    @app.get("/v1/stats", response_model=AuditStatsResponse, tags=["system"])
    async def get_stats(request: Request) -> AuditStatsResponse:
        service: AuditService = request.app.state.audit_service
        gate: ConcurrencyGate = request.app.state.concurrency_gate
        stats = await anyio.to_thread.run_sync(service.get_stats)
        return AuditStatsResponse(
            total_calls=stats.total_calls,
            counts_by_status=stats.counts_by_status,
            total_findings=stats.total_findings,
            total_redactions=stats.total_redactions,
            active_audits=gate.active,
            max_concurrent_audits=gate.max_concurrent,
            rejected_audits=gate.rejected,
        )

    return app
