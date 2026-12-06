"""ASGI middleware for request context, payload-size bounds, and backpressure."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from voiceguard.logging_utils import request_id_var

_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
_ACCESS_LOGGER = logging.getLogger("voiceguard.access")


class OverloadError(Exception):
    """Raised when in-flight audit concurrency exceeds configured admission capacity."""


class _PayloadTooLargeError(Exception):
    """Internal sentinel raised while streaming an oversized request body."""


class ConcurrencyGate:
    """Bounded async semaphore enforcing admission control and backpressure."""

    def __init__(self, max_concurrent: int, backpressure_timeout_ms: int = 25) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        if backpressure_timeout_ms < 0:
            raise ValueError("backpressure_timeout_ms must be >= 0")
        self._max_concurrent = max_concurrent
        self._timeout_seconds = backpressure_timeout_ms / 1000.0
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._active = 0
        self._rejected = 0

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    @property
    def active(self) -> int:
        return self._active

    @property
    def rejected(self) -> int:
        return self._rejected

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        acquired = False
        if self._timeout_seconds <= 0:
            if self._active >= self._max_concurrent or self._semaphore.locked():
                self._rejected += 1
                raise OverloadError("Server audit concurrency limit reached")
            await self._semaphore.acquire()
            acquired = True
        else:
            try:
                await asyncio.wait_for(
                    self._semaphore.acquire(),
                    timeout=self._timeout_seconds,
                )
                acquired = True
            except asyncio.TimeoutError as exc:
                self._rejected += 1
                raise OverloadError("Server audit concurrency limit reached") from exc

        self._active += 1
        try:
            yield
        finally:
            self._active -= 1
            if acquired:
                self._semaphore.release()


async def _send_json_error(
    send: Send,
    *,
    status_code: int,
    error: str,
    message: str,
    request_id: str,
) -> None:
    body = json.dumps(
        {
            "error": error,
            "message": message,
            "request_id": request_id,
            "details": [],
        },
        separators=(",", ":"),
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"x-request-id", request_id.encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class MaxBodySizeMiddleware:
    """Pure ASGI middleware bounding HTTP request payload bytes without full-body buffering."""

    def __init__(self, app: ASGIApp, *, max_bytes: int) -> None:
        self._app = app
        self._max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        req_id = request_id_var.get()
        for key, value in scope.get("headers", []):
            if key.lower() == b"content-length":
                try:
                    content_length = int(value.decode("ascii"))
                except (UnicodeDecodeError, ValueError):
                    await _send_json_error(
                        send,
                        status_code=400,
                        error="INVALID_CONTENT_LENGTH",
                        message="Invalid Content-Length header.",
                        request_id=req_id,
                    )
                    return
                if content_length < 0:
                    await _send_json_error(
                        send,
                        status_code=400,
                        error="INVALID_CONTENT_LENGTH",
                        message="Content-Length must be non-negative.",
                        request_id=req_id,
                    )
                    return
                if content_length > self._max_bytes:
                    await _send_json_error(
                        send,
                        status_code=413,
                        error="PAYLOAD_TOO_LARGE",
                        message=f"Request body exceeds max allowed size ({self._max_bytes} bytes).",
                        request_id=req_id,
                    )
                    return
                break

        received_bytes = 0
        body_too_large = False
        response_started = False

        async def guarded_receive() -> Message:
            nonlocal received_bytes, body_too_large
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > self._max_bytes:
                    body_too_large = True
                    raise _PayloadTooLargeError()
            return message

        async def tracked_send(message: Message) -> None:
            nonlocal response_started
            if body_too_large:
                # Suppress any downstream 400/500 emitted after FastAPI catches body read abort.
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self._app(scope, guarded_receive, tracked_send)
        except _PayloadTooLargeError:
            body_too_large = True

        if body_too_large and not response_started:
            await _send_json_error(
                send,
                status_code=413,
                error="PAYLOAD_TOO_LARGE",
                message=f"Request body exceeds max allowed size ({self._max_bytes} bytes).",
                request_id=req_id,
            )


class RequestContextMiddleware:
    """Assigns correlation request IDs and emits safe structured HTTP access logs."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        req_id = self._extract_or_create_request_id(scope)
        token = request_id_var.set(req_id)
        start = time.perf_counter()
        status_code = 500

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                headers = list(message.get("headers", []))
                if not any(k.lower() == b"x-request-id" for k, _ in headers):
                    headers.append((b"x-request-id", req_id.encode("ascii")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self._app(scope, receive, send_with_request_id)
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 3)
            _ACCESS_LOGGER.info(
                "http_request",
                extra={
                    "request_id": req_id,
                    "method": scope.get("method", ""),
                    "path": scope.get("path", ""),
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                },
            )
            request_id_var.reset(token)

    @staticmethod
    def _extract_or_create_request_id(scope: Scope) -> str:
        for key, value in scope.get("headers", []):
            if bytes(key).lower() == b"x-request-id":
                try:
                    candidate = bytes(value).decode("ascii").strip()
                except UnicodeDecodeError:
                    break
                if _SAFE_REQUEST_ID.fullmatch(candidate):
                    return candidate
                break
        return uuid.uuid4().hex[:16]
