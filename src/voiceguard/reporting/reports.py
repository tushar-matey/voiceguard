"""Secret-safe JSON and Markdown report generation for VoiceGuard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from voiceguard import __version__
from voiceguard.logging_utils import sanitize_log_value
from voiceguard.policies import DETERMINISTIC_EVALUATOR_VERSION, POLICY_VERSION
from voiceguard.schemas import AuditStatus, AuditVerdict


@dataclass(frozen=True, slots=True)
class BatchAuditItem:
    """Single input item outcome inside a CLI single or batch audit run."""

    index: int
    call_id: str | None
    verdict: AuditVerdict | None
    created: bool
    replayed: bool
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True)
class BatchAuditReportData:
    """Aggregated summary and items produced by an audit CLI invocation."""

    source_path: str
    db_path: str
    generated_at_utc: datetime
    items: list[BatchAuditItem]


def _sanitize_text(value: str | None) -> str | None:
    if value is None:
        return None
    return str(sanitize_log_value(value))


def build_batch_json_report(data: BatchAuditReportData) -> dict[str, Any]:
    """Build a machine-readable JSON report dictionary (never contains raw secrets)."""

    status_counts: dict[str, int] = {status.value: 0 for status in AuditStatus}
    created_count = 0
    replayed_count = 0
    error_count = 0
    total_findings = 0
    total_redactions = 0

    serialized_items: list[dict[str, Any]] = []
    for item in data.items:
        if item.verdict is not None:
            status_counts[item.verdict.status.value] = (
                status_counts.get(item.verdict.status.value, 0) + 1
            )
            if item.created:
                created_count += 1
            if item.replayed:
                replayed_count += 1
            total_findings += len(item.verdict.findings)
            total_redactions += item.verdict.redaction_count

            serialized_items.append(
                {
                    "index": item.index,
                    "call_id": item.verdict.call_id,
                    "outcome": "REPLAYED" if item.replayed else "CREATED",
                    "verdict": item.verdict.model_dump(mode="json"),
                    "error_code": None,
                    "error_message": None,
                }
            )
        else:
            error_count += 1
            err_code = item.error_code or "REJECTED_INVALID"
            if err_code in {"VALIDATION_ERROR", "UNSUPPORTED_POLICY_VERSION"}:
                status_counts[AuditStatus.REJECTED_INVALID.value] += 1
            elif err_code == "STORAGE_BUSY":
                status_counts[AuditStatus.FAILED_RETRYABLE.value] += 1
            serialized_items.append(
                {
                    "index": item.index,
                    "call_id": item.call_id,
                    "outcome": "ERROR",
                    "verdict": None,
                    "error_code": err_code,
                    "error_message": _sanitize_text(item.error_message),
                }
            )

    return {
        "report_type": "voiceguard_audit_report",
        "voiceguard_version": __version__,
        "policy_version": POLICY_VERSION,
        "deterministic_evaluator_version": DETERMINISTIC_EVALUATOR_VERSION,
        "generated_at_utc": data.generated_at_utc.astimezone(timezone.utc).isoformat(),
        "source_path": data.source_path,
        "db_path": data.db_path,
        "summary": {
            "total_records": len(data.items),
            "created": created_count,
            "replayed": replayed_count,
            "errors": error_count,
            "total_findings": total_findings,
            "total_redactions": total_redactions,
            "counts_by_status": status_counts,
        },
        "items": serialized_items,
    }


def render_batch_markdown_report(data: BatchAuditReportData) -> str:
    """Render a human-readable Markdown audit report (never contains raw secrets)."""

    report = build_batch_json_report(data)
    summary = report["summary"]
    lines: list[str] = [
        "# VoiceGuard Audit Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **VoiceGuard Version:** `{report['voiceguard_version']}`",
        f"- **Default Policy Pack:** `{report['policy_version']}` "
        f"(evaluator `{report['deterministic_evaluator_version']}`)",
        f"- **Input Source:** `{report['source_path']}`",
        f"- **Database:** `{report['db_path']}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total records processed | {summary['total_records']} |",
        f"| Newly persisted | {summary['created']} |",
        f"| Idempotent replays | {summary['replayed']} |",
        f"| Errors / conflicts | {summary['errors']} |",
        f"| Total findings | {summary['total_findings']} |",
        f"| Total redactions | {summary['total_redactions']} |",
        "",
        "### Counts by Status",
        "",
        "| Status | Count |",
        "|---|---|",
    ]
    for status_name, count in summary["counts_by_status"].items():
        lines.append(f"| `{status_name}` | {count} |")

    lines.extend(["", "## Record Details", ""])
    for entry in report["items"]:
        verdict = entry["verdict"]
        if verdict is None:
            lines.append(
                f"### Record #{entry['index']} (`{entry['call_id'] or 'unknown'}`) — "
                f"ERROR (`{entry['error_code']}`)"
            )
            lines.append(f"- **Message:** {entry['error_message']}")
            lines.append("")
            continue

        sev = verdict["highest_severity"] or "NONE"
        replay_tag = " *(replayed)*" if entry["outcome"] == "REPLAYED" else ""
        lines.append(
            f"### `{verdict['call_id']}` — `{verdict['status']}`{replay_tag}"
        )
        lines.append(
            f"- **Policy / Evaluator:** `{verdict['policy_version']}` / "
            f"`{verdict['deterministic_evaluator_version']}`"
        )
        lines.append(
            f"- **Highest Severity:** `{sev}` | **Risk Score:** `{verdict['risk_score']}/100` | "
            f"**Redactions:** `{verdict['redaction_count']}`"
        )
        sem = verdict["semantic_signal"]
        lines.append(
            f"- **Semantic Evaluator:** `{sem['status']}` (`{sem['evaluator_id']}` "
            f"v`{sem['evaluator_version']}`, model `{sem['model_version']}`)"
        )
        if verdict["integrity_warnings"]:
            warn_str = ", ".join(
                f"`{w['code']}` (x{w['count']})" for w in verdict["integrity_warnings"]
            )
            lines.append(f"- **Integrity Warnings:** {warn_str}")
        if verdict["findings"]:
            lines.append("- **Findings:**")
            for f in verdict["findings"]:
                ev_str = "; ".join(f["evidence"]) if f["evidence"] else "none"
                lines.append(
                    f"  - **`{f['rule_id']}`** (`{f['severity']}`, `{f['source']}`): "
                    f"{f['title']} — Evidence: {ev_str}"
                )
        else:
            lines.append("- **Findings:** None")
        lines.append("")

    return "\n".join(lines)


def write_json_file(path: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def write_text_file(path: str | Path, content: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target
