"""Concurrent HTTP load test against a strictly local VoiceGuard API server."""

from __future__ import annotations

import asyncio
import contextlib
import os
import random
import socket
import tempfile
import threading
import time
from array import array
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import uvicorn

from voiceguard import __version__
from voiceguard.api import create_app
from voiceguard.benchmarks.metrics import (
    LatencySummary,
    collect_environment_info,
    process_rss_mb,
    summarize_latencies,
)
from voiceguard.benchmarks.synthetic_scale import build_synthetic_envelope
from voiceguard.config import Settings

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True, slots=True)
class HttpLoadResult:
    """Measured results from a concurrent local HTTP load run."""

    generated_at_utc: datetime
    target_url: str
    spawned_local_server: bool
    total_requests: int
    concurrency: int
    duplicate_ratio: float
    seed: int
    wall_seconds: float
    throughput_rps: float
    latency_ms: LatencySummary
    status_code_counts: dict[str, int]
    replayed_count: int
    overload_503_count: int
    error_count: int
    cpu_user_seconds: float
    cpu_system_seconds: float
    rss_after_mb: float | None
    server_stats: dict[str, Any] | None
    environment: dict[str, Any]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "report_type": "voiceguard_http_load_test",
            "voiceguard_version": __version__,
            "generated_at_utc": self.generated_at_utc.isoformat(),
            "target_url": self.target_url,
            "spawned_local_server": self.spawned_local_server,
            "total_requests": self.total_requests,
            "concurrency": self.concurrency,
            "duplicate_ratio": self.duplicate_ratio,
            "seed": self.seed,
            "wall_seconds": round(self.wall_seconds, 4),
            "throughput_rps": round(self.throughput_rps, 2),
            "latency_ms": self.latency_ms.to_dict(),
            "status_code_counts": self.status_code_counts,
            "replayed_count": self.replayed_count,
            "overload_503_count": self.overload_503_count,
            "error_count": self.error_count,
            "cpu_user_seconds": round(self.cpu_user_seconds, 4),
            "cpu_system_seconds": round(self.cpu_system_seconds, 4),
            "rss_after_mb": round(self.rss_after_mb, 2)
            if self.rss_after_mb is not None
            else None,
            "server_stats": self.server_stats,
            "environment": self.environment,
        }

    def to_markdown(self) -> str:
        rss = f"{self.rss_after_mb:.2f} MiB" if self.rss_after_mb is not None else "n/a"
        lines = [
            "# VoiceGuard Concurrent HTTP Load Test Report",
            "",
            f"- **Generated (UTC):** `{self.generated_at_utc.isoformat()}`",
            f"- **Target URL (Loopback Only):** `{self.target_url}` "
            f"(spawned_local_server={self.spawned_local_server})",
            f"- **Requests / Concurrency:** {self.total_requests:,} / {self.concurrency}",
            f"- **Wall Time:** {self.wall_seconds:.3f}s",
            f"- **Throughput:** {self.throughput_rps:,.2f} req/sec",
            f"- **Latency (ms):** p50={self.latency_ms.p50_ms:.3f}, "
            f"p95={self.latency_ms.p95_ms:.3f}, p99={self.latency_ms.p99_ms:.3f}, "
            f"max={self.latency_ms.max_ms:.3f}",
            f"- **Replayed (`200`) / Overloaded (`503`) / Errors:** "
            f"{self.replayed_count} / {self.overload_503_count} / {self.error_count}",
            f"- **CPU Time:** user={self.cpu_user_seconds:.3f}s, "
            f"system={self.cpu_system_seconds:.3f}s | **RSS:** {rss}",
            "",
            "## HTTP Status Distribution",
            "",
            "| Status Code | Count |",
            "|---|---|",
        ]
        for code, count in sorted(self.status_code_counts.items()):
            lines.append(f"| `{code}` | {count:,} |")
        lines.append("")
        return "\n".join(lines)


def _validate_loopback_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme in {url!r}; use http://127.0.0.1:...")
    if parsed.hostname not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing non-loopback target {parsed.hostname!r}; "
            "HTTP load tests may only target localhost/127.0.0.1."
        )
    return url.rstrip("/")


def _bind_loopback_socket() -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    sock.setblocking(False)
    port = int(sock.getsockname()[1])
    return sock, port


class _LocalUvicornServer:
    """Runs an ephemeral local Uvicorn server on 127.0.0.1 in a daemon thread."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._sock, self.port = _bind_loopback_socket()
        app = create_app(settings)
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=self.port,
            log_config=None,
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        self._server.run(sockets=[self._sock])

    def start(self) -> str:
        self._thread.start()
        deadline = time.monotonic() + 10.0
        base_url = f"http://127.0.0.1:{self.port}"
        while time.monotonic() < deadline:
            if self._server.started:
                return base_url
            time.sleep(0.02)
        raise TimeoutError("Local Uvicorn server failed to start within 10s")

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)
        with contextlib.suppress(OSError):
            self._sock.close()


async def _drive_load(
    *,
    base_url: str,
    payloads: list[dict[str, Any]],
    concurrency: int,
) -> tuple[array[float], dict[str, int], int, int, int]:
    latencies_ms = array("d")
    status_counts: dict[str, int] = {}
    replayed = 0
    overloaded = 0
    errors = 0

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for p in payloads:
        queue.put_nowait(p)

    limits = httpx.Limits(
        max_connections=max(concurrency + 8, 32),
        max_keepalive_connections=max(concurrency, 16),
    )
    async with httpx.AsyncClient(
        base_url=base_url,
        timeout=httpx.Timeout(15.0),
        limits=limits,
    ) as client:
        async def _worker() -> None:
            nonlocal replayed, overloaded, errors
            while True:
                try:
                    body = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                t0 = time.perf_counter()
                try:
                    resp = await client.post("/v1/audits", json=body)
                    code_str = str(resp.status_code)
                    status_counts[code_str] = status_counts.get(code_str, 0) + 1
                    if resp.status_code == 200 and resp.json().get("replayed") is True:
                        replayed += 1
                    elif resp.status_code == 503:
                        overloaded += 1
                    elif resp.status_code >= 500:
                        errors += 1
                except httpx.HTTPError:
                    errors += 1
                    status_counts["CONNECTION_ERROR"] = (
                        status_counts.get("CONNECTION_ERROR", 0) + 1
                    )
                finally:
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    queue.task_done()

        workers = [asyncio.create_task(_worker()) for _ in range(concurrency)]
        await asyncio.gather(*workers)

    return latencies_ms, status_counts, replayed, overloaded, errors


def run_http_load_test(
    *,
    total_requests: int = 1_000,
    concurrency: int = 24,
    duplicate_ratio: float = 0.10,
    seed: int = 42,
    target_url: str | None = None,
    max_concurrent_audits: int = 16,
    backpressure_timeout_ms: int = 25,
) -> HttpLoadResult:
    """Run a concurrent HTTP load test against a local server."""

    if total_requests < 1:
        raise ValueError("total_requests must be >= 1")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if not (0.0 <= duplicate_ratio < 1.0):
        raise ValueError("duplicate_ratio must be in [0.0, 1.0)")

    rng = random.Random(seed)
    payloads: list[dict[str, Any]] = []
    seen_payloads: list[dict[str, Any]] = []
    for idx in range(total_requests):
        if seen_payloads and rng.random() < duplicate_ratio:
            payloads.append(seen_payloads[rng.randrange(len(seen_payloads))])
            continue
        env = build_synthetic_envelope(f"http-load-{idx:06d}", rng)
        dumped = env.model_dump(mode="json")
        payloads.append(dumped)
        if len(seen_payloads) < 128:
            seen_payloads.append(dumped)

    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    local_server: _LocalUvicornServer | None = None
    spawned = target_url is None

    if target_url is None:
        temp_dir = tempfile.TemporaryDirectory(prefix="voiceguard-http-")
        settings = Settings(
            db_path=str(Path(temp_dir.name) / "http_load.db"),
            busy_timeout_ms=5_000,
            max_concurrent_audits=max_concurrent_audits,
            backpressure_timeout_ms=backpressure_timeout_ms,
            semantic_timeout_seconds=1.0,
            log_level="WARNING",
        )
        local_server = _LocalUvicornServer(settings)
        resolved_url = local_server.start()
    else:
        resolved_url = _validate_loopback_url(target_url)

    try:
        # Quick warm-up GET /health
        with httpx.Client(base_url=resolved_url, timeout=5.0) as sync_client:
            health_resp = sync_client.get("/health")
            health_resp.raise_for_status()

        cpu_before = os.times()
        wall_start = time.perf_counter()
        latencies_ms, status_counts, replayed, overloaded, errors = asyncio.run(
            _drive_load(
                base_url=resolved_url,
                payloads=payloads,
                concurrency=concurrency,
            )
        )
        wall_seconds = time.perf_counter() - wall_start
        cpu_after = os.times()
        rss_after = process_rss_mb()

        server_stats: dict[str, Any] | None = None
        try:
            with httpx.Client(base_url=resolved_url, timeout=5.0) as sync_client:
                stats_resp = sync_client.get("/v1/stats")
                if stats_resp.status_code == 200:
                    server_stats = dict(stats_resp.json())
        except httpx.HTTPError:
            server_stats = None

        return HttpLoadResult(
            generated_at_utc=datetime.now(timezone.utc),
            target_url=resolved_url,
            spawned_local_server=spawned,
            total_requests=total_requests,
            concurrency=concurrency,
            duplicate_ratio=duplicate_ratio,
            seed=seed,
            wall_seconds=wall_seconds,
            throughput_rps=(total_requests / wall_seconds) if wall_seconds > 0 else 0.0,
            latency_ms=summarize_latencies(latencies_ms),
            status_code_counts=status_counts,
            replayed_count=replayed,
            overload_503_count=overloaded,
            error_count=errors,
            cpu_user_seconds=max(0.0, cpu_after.user - cpu_before.user),
            cpu_system_seconds=max(0.0, cpu_after.system - cpu_before.system),
            rss_after_mb=rss_after,
            server_stats=server_stats,
            environment=collect_environment_info(),
        )
    finally:
        if local_server is not None:
            local_server.stop()
        if temp_dir is not None:
            temp_dir.cleanup()
