"""Command-line interface for VoiceGuard auditing, reporting, and benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from voiceguard.benchmarks import (
    run_http_load_test,
    run_labelled_evaluation,
    run_scale_benchmark,
)
from voiceguard.demo import run_demo
from voiceguard.engine import AuditEngine
from voiceguard.policies import UnsupportedPolicyVersionError
from voiceguard.reporting import (
    BatchAuditItem,
    BatchAuditReportData,
    build_batch_json_report,
    render_batch_markdown_report,
    write_json_file,
    write_text_file,
)
from voiceguard.schemas import AuditStatus, CallEnvelope
from voiceguard.service import AuditService
from voiceguard.storage import (
    PayloadConflictError,
    SqliteAuditStore,
    StorageBusyError,
    StorageError,
)


def _load_records(path: Path) -> list[tuple[int, dict[str, Any] | None, str | None]]:
    """Load single JSON object, JSON array, or JSONL records safely."""

    raw_text = path.read_text(encoding="utf-8")
    stripped = raw_text.lstrip()
    if not stripped:
        raise ValueError(f"Input file {path} is empty")

    # Try full JSON document first (single object or JSON array).
    if stripped[0] in {"[", "{"}:
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                return [(0, parsed, None)]
            if isinstance(parsed, list):
                items: list[tuple[int, dict[str, Any] | None, str | None]] = []
                for idx, elem in enumerate(parsed):
                    if isinstance(elem, dict):
                        items.append((idx, elem, None))
                    else:
                        items.append((idx, None, "Record must be a JSON object"))
                return items
            raise ValueError("Top-level JSON must be an object or array of objects")
        except json.JSONDecodeError:
            # Fall through to JSONL parsing when multiple lines of JSON objects exist.
            if stripped[0] == "[":
                raise

    records: list[tuple[int, dict[str, Any] | None, str | None]] = []
    for idx, line in enumerate(raw_text.splitlines()):
        line_str = line.strip()
        if not line_str:
            continue
        try:
            obj = json.loads(line_str)
            if not isinstance(obj, dict):
                records.append((idx, None, "JSONL line must be a JSON object"))
            else:
                records.append((idx, obj, None))
        except json.JSONDecodeError as exc:
            records.append((idx, None, f"Invalid JSON on line {idx + 1}: {exc.msg}"))
    if not records:
        raise ValueError(f"No JSON records found in {path}")
    return records


def _run_audit_items(
    *,
    input_path: Path,
    db_path: Path,
    single_mode: bool,
    json_out: Path | None,
    md_out: Path | None,
    fail_on_violation: bool,
) -> int:
    if not input_path.exists():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 2

    try:
        raw_items = _load_records(input_path)
    except Exception as exc:  # noqa: BLE001
        print(f"Error reading {input_path}: {exc}", file=sys.stderr)
        return 2

    if single_mode and len(raw_items) != 1:
        print(
            f"Error: audit-one expects exactly 1 record, found {len(raw_items)}",
            file=sys.stderr,
        )
        return 2

    store = SqliteAuditStore(db_path)
    engine = AuditEngine(semantic_timeout_seconds=1.0)
    service = AuditService(engine=engine, store=store)
    results: list[BatchAuditItem] = []

    try:
        total = len(raw_items)
        for pos, (idx, raw_obj, parse_error) in enumerate(raw_items, start=1):
            if parse_error is not None or raw_obj is None:
                results.append(
                    BatchAuditItem(
                        index=idx,
                        call_id=None,
                        verdict=None,
                        created=False,
                        replayed=False,
                        error_code="INVALID_JSON",
                        error_message=parse_error or "Invalid record",
                    )
                )
                continue

            raw_call_id = (
                str(raw_obj["call_id"])
                if isinstance(raw_obj.get("call_id"), str)
                else None
            )
            try:
                envelope = CallEnvelope.model_validate(raw_obj)
                persisted = service.submit_audit(envelope)
                results.append(
                    BatchAuditItem(
                        index=idx,
                        call_id=persisted.verdict.call_id,
                        verdict=persisted.verdict,
                        created=persisted.created,
                        replayed=persisted.replayed,
                    )
                )
            except ValidationError:
                results.append(
                    BatchAuditItem(
                        index=idx,
                        call_id=raw_call_id,
                        verdict=None,
                        created=False,
                        replayed=False,
                        error_code="VALIDATION_ERROR",
                        error_message="Envelope failed Pydantic schema validation.",
                    )
                )
            except UnsupportedPolicyVersionError as exc:
                results.append(
                    BatchAuditItem(
                        index=idx,
                        call_id=raw_call_id,
                        verdict=None,
                        created=False,
                        replayed=False,
                        error_code="UNSUPPORTED_POLICY_VERSION",
                        error_message=str(exc),
                    )
                )
            except PayloadConflictError as exc:
                results.append(
                    BatchAuditItem(
                        index=idx,
                        call_id=raw_call_id,
                        verdict=None,
                        created=False,
                        replayed=False,
                        error_code="PAYLOAD_CONFLICT",
                        error_message=str(exc),
                    )
                )
            except StorageBusyError as exc:
                results.append(
                    BatchAuditItem(
                        index=idx,
                        call_id=raw_call_id,
                        verdict=None,
                        created=False,
                        replayed=False,
                        error_code="STORAGE_BUSY",
                        error_message=str(exc),
                    )
                )
            except StorageError as exc:
                results.append(
                    BatchAuditItem(
                        index=idx,
                        call_id=raw_call_id,
                        verdict=None,
                        created=False,
                        replayed=False,
                        error_code="STORAGE_ERROR",
                        error_message=str(exc),
                    )
                )

            if not single_mode and (pos % 100 == 0 or pos == total):
                print(f"Processed {pos}/{total} records...", file=sys.stderr)
    finally:
        service.close()

    report_data = BatchAuditReportData(
        source_path=str(input_path),
        db_path=str(db_path),
        generated_at_utc=datetime.now(timezone.utc),
        items=results,
    )
    json_payload = build_batch_json_report(report_data)

    if json_out is not None:
        write_json_file(json_out, json_payload)
    if md_out is not None:
        write_text_file(md_out, render_batch_markdown_report(report_data))

    summary = json_payload["summary"]
    print(
        json.dumps(
            {
                "summary": summary,
                "json_report": str(json_out) if json_out else None,
                "markdown_report": str(md_out) if md_out else None,
            },
            indent=2,
        )
    )

    has_errors = int(summary["errors"]) > 0
    has_violations = (
        int(summary["counts_by_status"].get(AuditStatus.AUDITED_VIOLATION.value, 0)) > 0
    )
    if has_errors or (fail_on_violation and has_violations):
        return 1
    return 0


def _handle_eval_labelled(args: argparse.Namespace) -> int:
    result = run_labelled_evaluation(dataset_path=args.dataset)
    payload = result.to_json_dict()
    if args.json_out is not None:
        write_json_file(args.json_out, payload)
    if args.md_out is not None:
        write_text_file(args.md_out, result.to_markdown())

    print(result.to_markdown())
    if args.min_f1 is not None and result.violation_detection.f1 < args.min_f1:
        print(
            f"Error: synthetic violation F1 {result.violation_detection.f1:.4f} "
            f"< required min-f1 {args.min_f1:.4f}",
            file=sys.stderr,
        )
        return 1
    return 0


def _handle_benchmark_100k(args: argparse.Namespace) -> int:
    result = run_scale_benchmark(
        count=args.count,
        seed=args.seed,
        duplicate_ratio=args.duplicate_ratio,
        persist=args.persist,
        db_path=args.db,
        track_allocations=args.tracemalloc,
    )
    payload = result.to_json_dict()
    if args.json_out is not None:
        write_json_file(args.json_out, payload)
    if args.md_out is not None:
        write_text_file(args.md_out, result.to_markdown())

    print(result.to_markdown())
    return 1 if result.error_count > 0 else 0


def _handle_load_test_http(args: argparse.Namespace) -> int:
    result = run_http_load_test(
        total_requests=args.requests,
        concurrency=args.concurrency,
        duplicate_ratio=args.duplicate_ratio,
        seed=args.seed,
        target_url=args.url,
        max_concurrent_audits=args.max_concurrent_audits,
        backpressure_timeout_ms=args.backpressure_timeout_ms,
    )
    payload = result.to_json_dict()
    if args.json_out is not None:
        write_json_file(args.json_out, payload)
    if args.md_out is not None:
        write_text_file(args.md_out, result.to_markdown())

    print(result.to_markdown())
    return 1 if result.error_count > 0 else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voiceguard",
        description="VoiceGuard CLI for voice-agent auditing, evaluation, and benchmarking.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("audit-one", "Audit a single post-call JSON envelope."),
        ("audit-batch", "Audit a JSON array or JSONL file of post-call envelopes."),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--input", required=True, type=Path, help="Input JSON or JSONL file path.")
        p.add_argument(
            "--db",
            default=Path("voiceguard.db"),
            type=Path,
            help="SQLite WAL database path (default: voiceguard.db).",
        )
        p.add_argument("--json-out", type=Path, default=None, help="Write JSON report to path.")
        p.add_argument("--md-out", type=Path, default=None, help="Write Markdown report to path.")
        p.add_argument(
            "--fail-on-violation",
            action="store_true",
            help="Exit with code 1 if any audited call results in AUDITED_VIOLATION.",
        )

    p_eval = sub.add_parser("eval-labelled", help="Run labelled synthetic accuracy evaluation.")
    p_eval.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional custom labelled JSON dataset path.",
    )
    p_eval.add_argument("--json-out", type=Path, default=None, help="Write JSON report to path.")
    p_eval.add_argument("--md-out", type=Path, default=None, help="Write Markdown report to path.")
    p_eval.add_argument(
        "--min-f1",
        type=float,
        default=None,
        help="Optional minimum synthetic violation F1 threshold.",
    )

    p_bench = sub.add_parser(
        "benchmark-100k",
        help="Run deterministic synthetic scale benchmark (default 100,000 calls).",
    )
    p_bench.add_argument("--count", type=int, default=100_000, help="Number of calls to evaluate.")
    p_bench.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed.")
    p_bench.add_argument(
        "--duplicate-ratio",
        type=float,
        default=0.05,
        help="Fraction of duplicate replay calls when persistence is enabled.",
    )
    p_bench.add_argument(
        "--persist",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Persist every call into SQLite WAL (use --no-persist for engine-only throughput).",
    )
    p_bench.add_argument("--db", type=Path, default=None, help="Optional SQLite DB path.")
    p_bench.add_argument(
        "--tracemalloc",
        action="store_true",
        help="Enable Python allocation tracing (adds CPU overhead).",
    )
    p_bench.add_argument("--json-out", type=Path, default=None, help="Write JSON report to path.")
    p_bench.add_argument("--md-out", type=Path, default=None, help="Write Markdown report to path.")

    p_http = sub.add_parser(
        "load-test-http",
        help="Run concurrent HTTP load test against a strictly local VoiceGuard API.",
    )
    p_http.add_argument("--requests", type=int, default=1_000, help="Total HTTP POST requests.")
    p_http.add_argument("--concurrency", type=int, default=24, help="Concurrent async workers.")
    p_http.add_argument(
        "--duplicate-ratio",
        type=float,
        default=0.10,
        help="Fraction of duplicate replay payloads.",
    )
    p_http.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed.")
    p_http.add_argument(
        "--url",
        type=str,
        default=None,
        help="Existing loopback server URL (omitted to spawn an ephemeral local server).",
    )
    p_http.add_argument(
        "--max-concurrent-audits",
        type=int,
        default=16,
        help="Server concurrency gate limit when spawning local server.",
    )
    p_http.add_argument(
        "--backpressure-timeout-ms",
        type=int,
        default=25,
        help="Server backpressure wait timeout (ms) when spawning local server.",
    )
    p_http.add_argument("--json-out", type=Path, default=None, help="Write JSON report to path.")
    p_http.add_argument("--md-out", type=Path, default=None, help="Write Markdown report to path.")

    sub.add_parser(
        "demo",
        help="Run the offline end-to-end sample evaluation and API demonstration.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "audit-one":
        return _run_audit_items(
            input_path=args.input,
            db_path=args.db,
            single_mode=True,
            json_out=args.json_out,
            md_out=args.md_out,
            fail_on_violation=args.fail_on_violation,
        )
    if args.command == "audit-batch":
        return _run_audit_items(
            input_path=args.input,
            db_path=args.db,
            single_mode=False,
            json_out=args.json_out,
            md_out=args.md_out,
            fail_on_violation=args.fail_on_violation,
        )
    if args.command == "eval-labelled":
        return _handle_eval_labelled(args)
    if args.command == "benchmark-100k":
        return _handle_benchmark_100k(args)
    if args.command == "load-test-http":
        return _handle_load_test_http(args)
    if args.command == "demo":
        return run_demo()

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
