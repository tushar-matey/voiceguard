"""Integration tests for CLI commands, labelled accuracy eval, and benchmark smoke runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voiceguard.benchmarks import (
    run_http_load_test,
    run_labelled_evaluation,
    run_scale_benchmark,
)
from voiceguard.cli import main


def _call_dict(call_id: str, text: str) -> dict:
    return {
        "call_id": call_id,
        "policy_version": "synthetic-v1",
        "metadata": {
            "agent_id": "agent-cli",
            "call_type": "customer_support",
            "caller_verified": True,
        },
        "transcript": [
            {
                "segment_id": "s0",
                "sequence_no": 0,
                "speaker": "AGENT",
                "text": text,
            }
        ],
        "tool_events": [],
    }


def test_cli_audit_one_and_fail_on_violation(tmp_path: Path) -> None:
    db_path = tmp_path / "cli_one.db"
    clean_file = tmp_path / "clean.json"
    viol_file = tmp_path / "viol.json"
    json_out = tmp_path / "out.json"
    md_out = tmp_path / "out.md"

    clean_file.write_text(
        json.dumps(_call_dict("cli-clean-1", "Hello, how may I assist you?")),
        encoding="utf-8",
    )
    viol_file.write_text(
        json.dumps(_call_dict("cli-viol-1", "I have processed your refund.")),
        encoding="utf-8",
    )

    rc_clean = main(
        [
            "audit-one",
            "--input",
            str(clean_file),
            "--db",
            str(db_path),
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
            "--fail-on-violation",
        ]
    )
    assert rc_clean == 0
    assert json_out.exists()
    assert md_out.exists()

    rc_viol = main(
        [
            "audit-one",
            "--input",
            str(viol_file),
            "--db",
            str(db_path),
            "--fail-on-violation",
        ]
    )
    assert rc_viol == 1

    missing_rc = main(["audit-one", "--input", str(tmp_path / "missing.json")])
    assert missing_rc == 2


def test_cli_audit_batch_jsonl_handles_replays_conflicts_and_malformed_lines(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cli_batch.db"
    batch_file = tmp_path / "batch.jsonl"
    json_out = tmp_path / "batch_report.json"
    md_out = tmp_path / "batch_report.md"

    lines = [
        json.dumps(_call_dict("batch-1", "Hello, glad to help.")),
        json.dumps(_call_dict("batch-1", "Hello, glad to help.")),  # replay
        json.dumps(_call_dict("batch-1", "Mutated conflict payload.")),  # conflict
        "{bad json line",
        json.dumps(_call_dict("batch-2", "I have processed your refund.")),
    ]
    batch_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rc = main(
        [
            "audit-batch",
            "--input",
            str(batch_file),
            "--db",
            str(db_path),
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    # Partial batch errors (conflict + malformed JSON) yield exit code 1.
    assert rc == 1

    report = json.loads(json_out.read_text(encoding="utf-8"))
    summary = report["summary"]
    assert summary["total_records"] == 5
    assert summary["created"] == 2
    assert summary["replayed"] == 1
    assert summary["errors"] == 2
    assert md_out.exists()


def test_labelled_synthetic_evaluation_per_policy_and_cli(tmp_path: Path) -> None:
    result = run_labelled_evaluation()
    assert result.total_cases == 27
    assert result.status_accuracy == 1.0
    assert result.exact_rule_set_accuracy == 1.0
    assert result.violation_detection.precision == 1.0
    assert result.violation_detection.recall == 1.0
    assert result.violation_detection.f1 == 1.0
    assert set(result.per_policy.keys()) == {
        "SYN-001",
        "SYN-002",
        "SYN-003",
        "SYN-004",
        "SYN-005",
    }
    for rule_metrics in result.per_policy.values():
        assert rule_metrics.tp >= 2
        assert rule_metrics.fp == 0
        assert rule_metrics.fn == 0
        assert rule_metrics.f1 == 1.0

    json_out = tmp_path / "eval.json"
    md_out = tmp_path / "eval.md"
    rc = main(
        [
            "eval-labelled",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
            "--min-f1",
            "0.95",
        ]
    )
    assert rc == 0
    eval_payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert eval_payload["is_synthetic"] is True
    assert "SYNTHETIC" in eval_payload["disclaimer"].upper()
    assert md_out.exists()


def test_scale_benchmark_smoke_is_deterministic_and_bounded(tmp_path: Path) -> None:
    res_engine = run_scale_benchmark(count=150, seed=7, persist=False, warmup_calls=10)
    res_db = run_scale_benchmark(
        count=150,
        seed=7,
        duplicate_ratio=0.10,
        persist=True,
        db_path=tmp_path / "bench_smoke.db",
        warmup_calls=10,
    )

    assert res_engine.total_calls == 150
    assert res_engine.error_count == 0
    assert res_engine.throughput_calls_per_sec > 0

    assert res_db.total_calls == 150
    assert res_db.error_count == 0
    assert res_db.replayed_count > 0
    assert res_db.workload_assumptions["sqlite_journal_mode"] == "wal"


def test_http_load_test_smoke_and_external_url_refusal() -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        run_http_load_test(
            total_requests=5,
            concurrency=1,
            target_url="https://example.com",
        )

    result = run_http_load_test(
        total_requests=30,
        concurrency=6,
        duplicate_ratio=0.15,
        seed=11,
        max_concurrent_audits=8,
        backpressure_timeout_ms=100,
    )
    assert result.spawned_local_server is True
    assert result.total_requests == 30
    assert result.error_count == 0
    assert result.throughput_rps > 0
    assert result.replayed_count > 0
    assert sum(result.status_code_counts.values()) == 30
