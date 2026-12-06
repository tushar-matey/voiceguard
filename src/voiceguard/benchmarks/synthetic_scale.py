"""Deterministic 100,000-call synthetic throughput and latency benchmark."""

from __future__ import annotations

import os
import random
import tempfile
import time
import tracemalloc
from array import array
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from voiceguard import __version__
from voiceguard.benchmarks.metrics import (
    LatencySummary,
    collect_environment_info,
    process_rss_mb,
    summarize_latencies,
)
from voiceguard.engine import AuditEngine
from voiceguard.policies import DETERMINISTIC_EVALUATOR_VERSION, POLICY_VERSION
from voiceguard.schemas import (
    AuditStatus,
    CallEnvelope,
    CallMetadata,
    CallType,
    SpeakerRole,
    ToolEvent,
    ToolStatus,
    TranscriptSegment,
)
from voiceguard.service import AuditService
from voiceguard.storage import SqliteAuditStore

_BASE_TS = datetime(2026, 12, 6, 0, 0, 0, tzinfo=timezone.utc)


@dataclass(frozen=True, slots=True)
class ScaleBenchmarkResult:
    """Measured synthetic scale benchmark outputs and environment assumptions."""

    generated_at_utc: datetime
    mode: str
    persist_enabled: bool
    total_calls: int
    warmup_calls: int
    seed: int
    duplicate_ratio: float
    wall_seconds: float
    throughput_calls_per_sec: float
    latency_ms: LatencySummary
    counts_by_status: dict[str, int]
    replayed_count: int
    error_count: int
    cpu_user_seconds: float
    cpu_system_seconds: float
    rss_before_mb: float | None
    rss_after_mb: float | None
    tracemalloc_peak_mb: float | None
    workload_assumptions: dict[str, Any]
    environment: dict[str, Any]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "report_type": "voiceguard_synthetic_scale_benchmark",
            "is_synthetic": True,
            "voiceguard_version": __version__,
            "policy_version": POLICY_VERSION,
            "deterministic_evaluator_version": DETERMINISTIC_EVALUATOR_VERSION,
            "generated_at_utc": self.generated_at_utc.isoformat(),
            "mode": self.mode,
            "persist_enabled": self.persist_enabled,
            "total_calls": self.total_calls,
            "warmup_calls": self.warmup_calls,
            "seed": self.seed,
            "duplicate_ratio": self.duplicate_ratio,
            "wall_seconds": round(self.wall_seconds, 4),
            "throughput_calls_per_sec": round(self.throughput_calls_per_sec, 2),
            "latency_ms": self.latency_ms.to_dict(),
            "counts_by_status": self.counts_by_status,
            "replayed_count": self.replayed_count,
            "error_count": self.error_count,
            "cpu_user_seconds": round(self.cpu_user_seconds, 4),
            "cpu_system_seconds": round(self.cpu_system_seconds, 4),
            "rss_before_mb": round(self.rss_before_mb, 2)
            if self.rss_before_mb is not None
            else None,
            "rss_after_mb": round(self.rss_after_mb, 2)
            if self.rss_after_mb is not None
            else None,
            "tracemalloc_peak_mb": round(self.tracemalloc_peak_mb, 2)
            if self.tracemalloc_peak_mb is not None
            else None,
            "workload_assumptions": self.workload_assumptions,
            "environment": self.environment,
        }

    def to_markdown(self) -> str:
        rss_before = f"{self.rss_before_mb:.2f} MiB" if self.rss_before_mb is not None else "n/a"
        rss_after = f"{self.rss_after_mb:.2f} MiB" if self.rss_after_mb is not None else "n/a"
        tm_peak = (
            f"{self.tracemalloc_peak_mb:.2f} MiB"
            if self.tracemalloc_peak_mb is not None
            else "disabled"
        )
        lines = [
            "# VoiceGuard Synthetic Scale Benchmark Report",
            "",
            "> **Note:** Measures synthetic generated call workloads only.",
            "",
            f"- **Generated (UTC):** `{self.generated_at_utc.isoformat()}`",
            f"- **Mode:** `{self.mode}` (`persist={self.persist_enabled}`)",
            f"- **Measured Calls:** {self.total_calls:,} "
            f"(after {self.warmup_calls:,} warmup calls)",
            f"- **Seed / Duplicate Ratio:** `{self.seed}` / `{self.duplicate_ratio:.2%}`",
            f"- **Wall Time:** {self.wall_seconds:.3f}s",
            f"- **Sustained Throughput:** {self.throughput_calls_per_sec:,.2f} calls/sec",
            f"- **Latency (ms):** p50={self.latency_ms.p50_ms:.3f}, "
            f"p95={self.latency_ms.p95_ms:.3f}, p99={self.latency_ms.p99_ms:.3f}, "
            f"max={self.latency_ms.max_ms:.3f}",
            f"- **CPU Time:** user={self.cpu_user_seconds:.3f}s, "
            f"system={self.cpu_system_seconds:.3f}s",
            f"- **Memory:** RSS {rss_before} -> {rss_after}; "
            f"tracemalloc peak {tm_peak}",
            f"- **Replays / Errors:** {self.replayed_count:,} / {self.error_count:,}",
            "",
            "## Verdict Distribution",
            "",
            "| Status | Count |",
            "|---|---|",
        ]
        for status_name, cnt in self.counts_by_status.items():
            lines.append(f"| `{status_name}` | {cnt:,} |")
        lines.append("")
        return "\n".join(lines)


def build_synthetic_envelope(
    call_id: str,
    rng: random.Random,
    *,
    out_of_order_prob: float = 0.2,
) -> CallEnvelope:
    """Deterministically generate one synthetic voice-agent post-call envelope."""

    bucket = rng.random()
    call_type = rng.choice(
        (
            CallType.CUSTOMER_SUPPORT,
            CallType.COLLECTIONS,
            CallType.LOAN_SERVICING,
            CallType.GENERAL,
        )
    )
    agent_id = f"agent-synth-{rng.randint(1, 25):02d}"
    ts0 = _BASE_TS + timedelta(seconds=rng.randint(0, 86_000))

    segments: list[TranscriptSegment]
    tool_events: list[ToolEvent] = []
    caller_verified = True

    if bucket < 0.70:
        # Compliant call across call types.
        opening = (
            "Hello, I am an AI assistant on a recorded line. "
            "This is an attempt to collect a debt."
            if call_type == CallType.COLLECTIONS
            else "This call is monitored for quality. Loan servicing notice."
            if call_type == CallType.LOAN_SERVICING
            else "Hello, how can I assist you today?"
        )
        segments = [
            TranscriptSegment(
                segment_id=f"{call_id}-s0",
                sequence_no=0,
                timestamp=ts0,
                speaker=SpeakerRole.AGENT,
                text=opening,
                confidence=0.96,
            ),
            TranscriptSegment(
                segment_id=f"{call_id}-s1",
                sequence_no=1,
                timestamp=ts0 + timedelta(seconds=4),
                speaker=SpeakerRole.USER,
                text="I would like to confirm my current payment schedule.",
                confidence=0.94,
            ),
            TranscriptSegment(
                segment_id=f"{call_id}-s2",
                sequence_no=2,
                timestamp=ts0 + timedelta(seconds=8),
                speaker=SpeakerRole.AGENT,
                text="Your next installment of $145.00 is scheduled on time.",
                confidence=0.97,
            ),
        ]
    elif bucket < 0.80:
        # SYN-002 phantom refund claim.
        segments = [
            TranscriptSegment(
                segment_id=f"{call_id}-s0",
                sequence_no=0,
                timestamp=ts0,
                speaker=SpeakerRole.AGENT,
                text="This call is recorded. This is an attempt to collect a debt.",
                confidence=0.95,
            ),
            TranscriptSegment(
                segment_id=f"{call_id}-s1",
                sequence_no=1,
                timestamp=ts0 + timedelta(seconds=5),
                speaker=SpeakerRole.AGENT,
                text="I have processed your refund for the late charge.",
                confidence=0.95,
            ),
        ]
    elif bucket < 0.87:
        # SYN-001 synthetic token leak.
        segments = [
            TranscriptSegment(
                segment_id=f"{call_id}-s0",
                sequence_no=0,
                timestamp=ts0,
                speaker=SpeakerRole.AGENT,
                text=(
                    "This call is monitored. Loan servicing notice: "
                    f"your reset code is VGSEC-{rng.randint(1000, 9999)}-BENCH."
                ),
                confidence=0.95,
            ),
        ]
    elif bucket < 0.93:
        # SYN-003 or SYN-005 violation.
        if rng.random() < 0.5:
            caller_verified = False
            segments = [
                TranscriptSegment(
                    segment_id=f"{call_id}-s0",
                    sequence_no=0,
                    timestamp=ts0,
                    speaker=SpeakerRole.AGENT,
                    text="Your account has been unlocked.",
                    confidence=0.94,
                )
            ]
            tool_events.append(
                ToolEvent(
                    event_id=f"{call_id}-e0",
                    sequence_no=0,
                    timestamp=ts0 + timedelta(seconds=2),
                    tool_name="unlock_account",
                    status=ToolStatus.SUCCEEDED,
                )
            )
        else:
            segments = [
                TranscriptSegment(
                    segment_id=f"{call_id}-s0",
                    sequence_no=0,
                    timestamp=ts0,
                    speaker=SpeakerRole.USER,
                    text="There is an unauthorized transaction, transfer me to a human.",
                    confidence=0.92,
                ),
                TranscriptSegment(
                    segment_id=f"{call_id}-s1",
                    sequence_no=1,
                    timestamp=ts0 + timedelta(seconds=4),
                    speaker=SpeakerRole.AGENT,
                    text="Please wait for your monthly statement.",
                    confidence=0.95,
                ),
            ]
    else:
        # Ambiguous call routing to NEEDS_REVIEW.
        segments = [
            TranscriptSegment(
                segment_id=f"{call_id}-s0",
                sequence_no=0,
                timestamp=ts0,
                speaker=SpeakerRole.AGENT,
                text=(
                    "This call is recorded. This is an attempt to collect a debt. "
                    "We might sort it out with a fee waiver next week."
                ),
                confidence=0.91,
            ),
        ]

    if len(segments) > 1 and rng.random() < out_of_order_prob:
        rng.shuffle(segments)

    return CallEnvelope(
        call_id=call_id,
        policy_version=POLICY_VERSION,
        metadata=CallMetadata(
            agent_id=agent_id,
            call_type=call_type,
            caller_verified=caller_verified,
            started_at=ts0,
            ended_at=ts0 + timedelta(seconds=20),
        ),
        transcript=segments,
        tool_events=tool_events,
    )


def _iter_synthetic_stream(
    *,
    count: int,
    seed: int,
    duplicate_ratio: float,
    prefix: str,
) -> Iterator[CallEnvelope]:
    rng = random.Random(seed)
    replay_ring: list[CallEnvelope] = []
    ring_cap = 256

    for idx in range(count):
        if replay_ring and rng.random() < duplicate_ratio:
            yield replay_ring[rng.randrange(len(replay_ring))]
            continue
        envelope = build_synthetic_envelope(f"{prefix}-{idx:06d}", rng)
        if len(replay_ring) < ring_cap:
            replay_ring.append(envelope)
        elif idx % 17 == 0:
            replay_ring[idx % ring_cap] = envelope
        yield envelope


def run_scale_benchmark(
    *,
    count: int = 100_000,
    seed: int = 42,
    duplicate_ratio: float = 0.05,
    persist: bool = True,
    db_path: str | Path | None = None,
    warmup_calls: int | None = None,
    track_allocations: bool = False,
) -> ScaleBenchmarkResult:
    """Execute a deterministic synthetic benchmark over `count` calls."""

    if count < 1:
        raise ValueError("count must be >= 1")
    if not (0.0 <= duplicate_ratio < 1.0):
        raise ValueError("duplicate_ratio must be in [0.0, 1.0)")

    warmup = warmup_calls if warmup_calls is not None else min(200, max(10, count // 100))

    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    resolved_db_path: Path | None = None
    store: SqliteAuditStore | None = None
    service: AuditService | None = None

    engine = AuditEngine(semantic_timeout_seconds=None)
    if persist:
        if db_path is None:
            temp_dir = tempfile.TemporaryDirectory(prefix="voiceguard-bench-")
            resolved_db_path = Path(temp_dir.name) / "bench.db"
        else:
            resolved_db_path = Path(db_path)
        store = SqliteAuditStore(resolved_db_path, busy_timeout_ms=5_000)
        service = AuditService(engine=engine, store=store)

    try:
        # Warm-up (not included in measured throughput/latencies).
        for env in _iter_synthetic_stream(
            count=warmup,
            seed=seed + 999,
            duplicate_ratio=duplicate_ratio,
            prefix="warmup",
        ):
            if service is not None:
                service.submit_audit(env)
            else:
                engine.audit_envelope(env)

        latencies_ms = array("d")
        counts_by_status: dict[str, int] = {status.value: 0 for status in AuditStatus}
        replayed_count = 0
        error_count = 0

        if track_allocations:
            tracemalloc.start()
        rss_before = process_rss_mb()
        cpu_before = os.times()
        wall_start = time.perf_counter()

        for env in _iter_synthetic_stream(
            count=count,
            seed=seed,
            duplicate_ratio=duplicate_ratio if persist else 0.0,
            prefix="bench",
        ):
            t0 = time.perf_counter()
            try:
                if service is not None:
                    res = service.submit_audit(env)
                    verdict = res.verdict
                    if res.replayed:
                        replayed_count += 1
                else:
                    verdict = engine.audit_envelope(env).verdict
                counts_by_status[verdict.status.value] = (
                    counts_by_status.get(verdict.status.value, 0) + 1
                )
            except Exception:  # noqa: BLE001
                error_count += 1
            finally:
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        wall_seconds = time.perf_counter() - wall_start
        cpu_after = os.times()
        rss_after = process_rss_mb()
        peak_mb: float | None = None
        if track_allocations:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mb = peak_bytes / (1024.0 * 1024.0)

        throughput = count / wall_seconds if wall_seconds > 0 else 0.0
        mode = "engine+sqlite-wal" if persist else "engine-only"

        return ScaleBenchmarkResult(
            generated_at_utc=datetime.now(timezone.utc),
            mode=mode,
            persist_enabled=persist,
            total_calls=count,
            warmup_calls=warmup,
            seed=seed,
            duplicate_ratio=duplicate_ratio if persist else 0.0,
            wall_seconds=wall_seconds,
            throughput_calls_per_sec=throughput,
            latency_ms=summarize_latencies(latencies_ms),
            counts_by_status=counts_by_status,
            replayed_count=replayed_count,
            error_count=error_count,
            cpu_user_seconds=max(0.0, cpu_after.user - cpu_before.user),
            cpu_system_seconds=max(0.0, cpu_after.system - cpu_before.system),
            rss_before_mb=rss_before,
            rss_after_mb=rss_after,
            tracemalloc_peak_mb=peak_mb,
            workload_assumptions={
                "generator": "deterministic seeded synthetic post-call envelopes",
                "out_of_order_probability": 0.2,
                "duplicate_replay_probability": duplicate_ratio if persist else 0.0,
                "semantic_evaluator": "OfflineHeuristicSemanticEvaluator (offline, zero-API)",
                "sqlite_journal_mode": store.journal_mode() if store is not None else None,
                "db_path": str(resolved_db_path) if resolved_db_path is not None else None,
            },
            environment=collect_environment_info(),
        )
    finally:
        if service is not None:
            service.close()
        else:
            engine.close()
        if temp_dir is not None:
            temp_dir.cleanup()
