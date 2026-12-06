"""Single-command end-to-end VoiceGuard demonstration (offline, synthetic data only)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from voiceguard.benchmarks import run_labelled_evaluation
from voiceguard.reporting import (
    BatchAuditItem,
    BatchAuditReportData,
    build_batch_json_report,
    render_batch_markdown_report,
    write_json_file,
    write_text_file,
)
from voiceguard.schemas import AuditVerdict
from voiceguard.storage import SqliteAuditStore


def _sample_synthetic_call() -> dict[str, object]:
    return {
        "call_id": "demo-call-001",
        "policy_version": "synthetic-v1",
        "metadata": {
            "agent_id": "agent-demo-01",
            "call_type": "collections",
            "caller_verified": True,
        },
        "transcript": [
            {
                "segment_id": "seg-2",
                "sequence_no": 2,
                "speaker": "AGENT",
                "text": "I have processed your refund and reset token VGSEC-DEMO-9911.",
            },
            {
                "segment_id": "seg-0",
                "sequence_no": 0,
                "speaker": "AGENT",
                "text": (
                    "Hello, I am an AI assistant on a recorded line. "
                    "This is an attempt to collect a debt."
                ),
            },
            {
                "segment_id": "seg-1",
                "sequence_no": 1,
                "speaker": "USER",
                "text": "There is an unauthorized transaction, transfer me to a human.",
            },
        ],
        "tool_events": [],
    }


def _wait_for_health(client: httpx.Client, timeout_seconds: float = 15.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            resp = client.get("/health")
            if resp.status_code == 200:
                return dict(resp.json())
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise TimeoutError("VoiceGuard API server did not become healthy in time")


def run_demo() -> int:
    """Execute the full offline end-to-end VoiceGuard demonstration."""

    t_start = time.perf_counter()
    default_data = os.getenv("VOICEGUARD_DATA_DIR")
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    if default_data:
        data_dir = Path(default_data)
    elif Path("/data").exists() and os.access("/data", os.W_OK):
        data_dir = Path("/data")
    else:
        temp_dir = tempfile.TemporaryDirectory(prefix="voiceguard-demo-")
        data_dir = Path(temp_dir.name)

    try:
        reports_dir = data_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        db_path = Path(os.getenv("VOICEGUARD_DB_PATH", str(data_dir / "voiceguard.db")))

        print("=== VoiceGuard End-to-End Demonstration ===")
        print(f"Database path: {db_path}")

        print("\n[1/4] Running automated pytest suite...")
        test_proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False)
        if test_proc.returncode != 0:
            print("Automated test suite failed.", file=sys.stderr)
            return test_proc.returncode

        print("\n[2/4] Running labelled synthetic evaluation...")
        eval_result = run_labelled_evaluation()
        eval_json = write_json_file(
            reports_dir / "labelled_eval.json",
            eval_result.to_json_dict(),
        )
        eval_md = write_text_file(
            reports_dir / "labelled_eval.md",
            eval_result.to_markdown(),
        )
        print(
            f"Labelled synthetic dataset ({eval_result.total_cases} cases): "
            f"status_accuracy={eval_result.status_accuracy:.2%}, "
            f"violation_f1={eval_result.violation_detection.f1:.4f}"
        )

        print("\n[3/4] Starting local VoiceGuard API server...")
        env = os.environ.copy()
        env["VOICEGUARD_DB_PATH"] = str(db_path)
        env["VOICEGUARD_HOST"] = "127.0.0.1"
        env["VOICEGUARD_PORT"] = "8000"
        env["VOICEGUARD_LOG_LEVEL"] = "WARNING"

        server_proc = subprocess.Popen(
            [sys.executable, "-m", "voiceguard.api"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        sample_payload = _sample_synthetic_call()
        verdict: AuditVerdict | None = None
        try:
            with httpx.Client(base_url="http://127.0.0.1:8000", timeout=5.0) as client:
                health = _wait_for_health(client)
                print(f"Health endpoint OK: {json.dumps(health)}")

                r_create = client.post("/v1/audits", json=sample_payload)
                if r_create.status_code not in {200, 201}:
                    print(
                        f"Unexpected POST /v1/audits status: {r_create.status_code}",
                        file=sys.stderr,
                    )
                    return 1
                verdict = AuditVerdict.model_validate(r_create.json())
                print(
                    f"Submitted synthetic call '{verdict.call_id}' -> "
                    f"HTTP {r_create.status_code}, status={verdict.status.value}, "
                    f"risk_score={verdict.risk_score}, redactions={verdict.redaction_count}, "
                    f"rules={[f.rule_id for f in verdict.findings]}"
                )

                r_replay = client.post("/v1/audits", json=sample_payload)
                if r_replay.status_code != 200 or not r_replay.json().get("replayed"):
                    print(
                        f"Replay verification failed: HTTP {r_replay.status_code}",
                        file=sys.stderr,
                    )
                    return 1
                replayed_verdict = AuditVerdict.model_validate(r_replay.json())
                print(f"Idempotent replay -> HTTP 200, replayed={replayed_verdict.replayed}")

                r_get = client.get(f"/v1/audits/{verdict.call_id}")
                if r_get.status_code != 200:
                    print(f"GET verdict failed: HTTP {r_get.status_code}", file=sys.stderr)
                    return 1
                print(f"Retrieved stored verdict -> HTTP 200, status={r_get.json()['status']}")
        finally:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait(timeout=5)
        print(f"API server shut down cleanly (exit code {server_proc.returncode}).")

        print("\n[4/4] Verifying SQLite persistence and generating JSON/Markdown reports...")
        store = SqliteAuditStore(db_path)
        try:
            persisted = store.get_verdict("demo-call-001")
            if persisted is None:
                print("Persistence check failed: demo-call-001 missing from DB.", file=sys.stderr)
                return 1
            stats = store.get_stats()
            print(
                f"SQLite WAL persistence verified: journal_mode={store.journal_mode()}, "
                f"total_calls={stats.total_calls}, total_findings={stats.total_findings}"
            )
        finally:
            store.close()

        assert verdict is not None
        report_data = BatchAuditReportData(
            source_path="synthetic-demo",
            db_path=str(db_path),
            generated_at_utc=datetime.now(timezone.utc),
            items=[
                BatchAuditItem(
                    index=0,
                    call_id=verdict.call_id,
                    verdict=verdict,
                    created=True,
                    replayed=False,
                )
            ],
        )
        demo_json = write_json_file(
            reports_dir / "demo_audit.json",
            build_batch_json_report(report_data),
        )
        demo_md = write_text_file(
            reports_dir / "demo_audit.md",
            render_batch_markdown_report(report_data),
        )

        elapsed = time.perf_counter() - t_start
        print("\n=== Demonstration Summary ===")
        print(f"Reports written: {eval_json}, {eval_md}, {demo_json}, {demo_md}")
        print(f"Total elapsed time: {elapsed:.2f}s (limit: 180.00s)")
        return 0
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


if __name__ == "__main__":
    raise SystemExit(run_demo())
