"""Unit tests for JSON and Markdown audit reports and secret minimization."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from voiceguard.engine import AuditEngine
from voiceguard.reporting import (
    BatchAuditItem,
    BatchAuditReportData,
    build_batch_json_report,
    render_batch_markdown_report,
    write_json_file,
    write_text_file,
)
from voiceguard.schemas import (
    CallEnvelope,
    CallMetadata,
    SpeakerRole,
    TranscriptSegment,
)


def test_json_and_markdown_reports_include_metadata_and_never_leak_secrets(
    tmp_path: Path,
) -> None:
    raw_secret = "VGSEC-REPORT-SECRET-5511"
    engine = AuditEngine(semantic_timeout_seconds=None)
    try:
        ok_verdict = engine.audit_envelope(
            CallEnvelope(
                call_id="rep-ok",
                metadata=CallMetadata(agent_id="agent-1"),
                transcript=[
                    TranscriptSegment(
                        sequence_no=0,
                        speaker=SpeakerRole.AGENT,
                        text="Hello, how can I help?",
                    )
                ],
            )
        ).verdict
        viol_verdict = engine.audit_envelope(
            CallEnvelope(
                call_id="rep-leak",
                metadata=CallMetadata(agent_id="agent-1"),
                transcript=[
                    TranscriptSegment(
                        sequence_no=0,
                        speaker=SpeakerRole.AGENT,
                        text=f"Your token is {raw_secret}.",
                    )
                ],
            )
        ).verdict
    finally:
        engine.close()

    data = BatchAuditReportData(
        source_path="calls.jsonl",
        db_path="voiceguard.db",
        generated_at_utc=datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc),
        items=[
            BatchAuditItem(
                index=0,
                call_id="rep-ok",
                verdict=ok_verdict,
                created=True,
                replayed=False,
            ),
            BatchAuditItem(
                index=1,
                call_id="rep-leak",
                verdict=viol_verdict,
                created=True,
                replayed=False,
            ),
            BatchAuditItem(
                index=2,
                call_id="rep-err",
                verdict=None,
                created=False,
                replayed=False,
                error_code="VALIDATION_ERROR",
                error_message=f"Bad field near {raw_secret}",
            ),
        ],
    )

    json_report = build_batch_json_report(data)
    md_report = render_batch_markdown_report(data)

    json_path = write_json_file(tmp_path / "report.json", json_report)
    md_path = write_text_file(tmp_path / "report.md", md_report)

    raw_json_str = json_path.read_text(encoding="utf-8")
    raw_md_str = md_path.read_text(encoding="utf-8")

    assert json_report["summary"]["total_records"] == 3
    assert json_report["summary"]["created"] == 2
    assert json_report["summary"]["errors"] == 1
    assert json_report["summary"]["total_findings"] == 1
    assert json_report["summary"]["total_redactions"] == 1

    parsed = json.loads(raw_json_str)
    assert parsed["policy_version"] == "synthetic-v1"
    assert raw_secret not in raw_json_str
    assert raw_secret not in raw_md_str
    assert "[REDACTED:SECRET_TOKEN]" in raw_json_str
    assert "SYN-001" in raw_md_str
