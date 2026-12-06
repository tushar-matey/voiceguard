"""Reproducible evaluation runner over the labelled synthetic dataset."""

from __future__ import annotations

import importlib.resources
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from voiceguard import __version__
from voiceguard.benchmarks.metrics import collect_environment_info
from voiceguard.engine import AuditEngine
from voiceguard.policies import DETERMINISTIC_EVALUATOR_VERSION, POLICY_VERSION
from voiceguard.schemas import AuditStatus, CallEnvelope

_RULES_TO_TRACK = ("SYN-001", "SYN-002", "SYN-003", "SYN-004", "SYN-005")


@dataclass(frozen=True, slots=True)
class BinaryMetrics:
    """Precision/recall/F1 metrics for binary classification."""

    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


@dataclass(frozen=True, slots=True)
class CaseEvalOutcome:
    """Per-case comparison between expected synthetic label and actual verdict."""

    label: str
    call_id: str
    expected_status: str
    predicted_status: str
    expected_rules: tuple[str, ...]
    predicted_rules: tuple[str, ...]
    status_matched: bool
    rules_matched: bool


@dataclass(frozen=True, slots=True)
class LabelledEvalResult:
    """Complete labelled synthetic accuracy evaluation report."""

    dataset_id: str
    disclaimer: str
    generated_at_utc: datetime
    total_cases: int
    status_accuracy: float
    exact_rule_set_accuracy: float
    violation_detection: BinaryMetrics
    per_policy: dict[str, BinaryMetrics]
    status_confusion: dict[str, dict[str, int]]
    cases: list[CaseEvalOutcome]
    environment: dict[str, Any]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "report_type": "voiceguard_labelled_synthetic_evaluation",
            "is_synthetic": True,
            "disclaimer": self.disclaimer,
            "dataset_id": self.dataset_id,
            "voiceguard_version": __version__,
            "policy_version": POLICY_VERSION,
            "deterministic_evaluator_version": DETERMINISTIC_EVALUATOR_VERSION,
            "generated_at_utc": self.generated_at_utc.isoformat(),
            "environment": self.environment,
            "total_cases": self.total_cases,
            "status_accuracy": round(self.status_accuracy, 4),
            "exact_rule_set_accuracy": round(self.exact_rule_set_accuracy, 4),
            "violation_detection": self.violation_detection.to_dict(),
            "per_policy": {k: v.to_dict() for k, v in self.per_policy.items()},
            "status_confusion": self.status_confusion,
            "cases": [
                {
                    "label": c.label,
                    "call_id": c.call_id,
                    "expected_status": c.expected_status,
                    "predicted_status": c.predicted_status,
                    "expected_rules": list(c.expected_rules),
                    "predicted_rules": list(c.predicted_rules),
                    "status_matched": c.status_matched,
                    "rules_matched": c.rules_matched,
                }
                for c in self.cases
            ],
        }

    def to_markdown(self) -> str:
        lines = [
            "# VoiceGuard Labelled Synthetic Evaluation Report",
            "",
            f"> **Disclaimer:** {self.disclaimer}",
            "",
            f"- **Dataset ID:** `{self.dataset_id}`",
            f"- **Generated (UTC):** `{self.generated_at_utc.isoformat()}`",
            f"- **Policy Pack / Evaluator:** `{POLICY_VERSION}` / "
            f"`{DETERMINISTIC_EVALUATOR_VERSION}`",
            f"- **Total Synthetic Cases:** {self.total_cases}",
            f"- **Status Accuracy:** {self.status_accuracy * 100:.2f}%",
            f"- **Exact Rule-Set Accuracy:** {self.exact_rule_set_accuracy * 100:.2f}%",
            "",
            "## Overall Violation Detection (Synthetic)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| True Positives (TP) | {self.violation_detection.tp} |",
            f"| False Positives (FP) | {self.violation_detection.fp} |",
            f"| True Negatives (TN) | {self.violation_detection.tn} |",
            f"| False Negatives (FN) | {self.violation_detection.fn} |",
            f"| Precision | {self.violation_detection.precision:.4f} |",
            f"| Recall | {self.violation_detection.recall:.4f} |",
            f"| F1 Score | {self.violation_detection.f1:.4f} |",
            "",
            "## Per-Policy Metrics (Synthetic)",
            "",
            "| Rule ID | TP | FP | TN | FN | Precision | Recall | F1 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for rule_id, metrics in self.per_policy.items():
            lines.append(
                f"| `{rule_id}` | {metrics.tp} | {metrics.fp} | {metrics.tn} | {metrics.fn} | "
                f"{metrics.precision:.4f} | {metrics.recall:.4f} | {metrics.f1:.4f} |"
            )

        lines.extend(
            [
                "",
                "## Status Confusion Matrix (Expected -> Predicted)",
                "",
                "| Expected \\ Predicted | AUDITED_PASS | AUDITED_VIOLATION | NEEDS_REVIEW |",
                "|---|---|---|---|",
            ]
        )
        for exp_status, preds in self.status_confusion.items():
            lines.append(
                f"| `{exp_status}` | {preds.get('AUDITED_PASS', 0)} | "
                f"{preds.get('AUDITED_VIOLATION', 0)} | {preds.get('NEEDS_REVIEW', 0)} |"
            )
        lines.append("")
        return "\n".join(lines)


def _compute_binary(tp: int, fp: int, tn: int, fn: int) -> BinaryMetrics:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0 if (tp + fn) == 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0 if (tp + fp) == 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return BinaryMetrics(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def _load_dataset(dataset_path: str | Path | None) -> dict[str, Any]:
    if dataset_path is not None:
        raw = Path(dataset_path).read_text(encoding="utf-8")
        return dict(json.loads(raw))
    resource = importlib.resources.files("voiceguard.datasets").joinpath(
        "labelled_synthetic_calls.json"
    )
    return dict(json.loads(resource.read_text(encoding="utf-8")))


def run_labelled_evaluation(
    dataset_path: str | Path | None = None,
) -> LabelledEvalResult:
    """Evaluate the deterministic policy pack + offline engine against labelled synthetic data."""

    payload = _load_dataset(dataset_path)
    dataset_id = str(payload.get("dataset_id", "custom-labelled-dataset"))
    disclaimer = str(
        payload.get(
            "disclaimer",
            "SYNTHETIC BENCHMARK DATASET ONLY. Does not represent production policies.",
        )
    )
    raw_cases = list(payload["cases"])

    engine = AuditEngine(semantic_timeout_seconds=None)
    outcomes: list[CaseEvalOutcome] = []
    confusion: dict[str, dict[str, int]] = {}

    v_tp = v_fp = v_tn = v_fn = 0
    rule_counts: dict[str, list[int]] = {r: [0, 0, 0, 0] for r in _RULES_TO_TRACK}

    try:
        for entry in raw_cases:
            envelope = CallEnvelope.model_validate(entry["envelope"])
            verdict = engine.audit_envelope(envelope).verdict

            exp_status = str(entry["expected_status"])
            pred_status = verdict.status.value
            exp_rules = tuple(sorted(str(r) for r in entry.get("expected_rules", [])))
            pred_rules = tuple(sorted({f.rule_id for f in verdict.findings}))

            outcomes.append(
                CaseEvalOutcome(
                    label=str(entry.get("label", envelope.call_id)),
                    call_id=envelope.call_id,
                    expected_status=exp_status,
                    predicted_status=pred_status,
                    expected_rules=exp_rules,
                    predicted_rules=pred_rules,
                    status_matched=(exp_status == pred_status),
                    rules_matched=(exp_rules == pred_rules),
                )
            )

            bucket = confusion.setdefault(exp_status, {})
            bucket[pred_status] = bucket.get(pred_status, 0) + 1

            exp_viol = exp_status == AuditStatus.AUDITED_VIOLATION.value
            pred_viol = pred_status == AuditStatus.AUDITED_VIOLATION.value
            if exp_viol and pred_viol:
                v_tp += 1
            elif not exp_viol and pred_viol:
                v_fp += 1
            elif not exp_viol and not pred_viol:
                v_tn += 1
            else:
                v_fn += 1

            exp_set = set(exp_rules)
            pred_set = set(pred_rules)
            for rule_id in _RULES_TO_TRACK:
                in_exp = rule_id in exp_set
                in_pred = rule_id in pred_set
                counts = rule_counts[rule_id]
                if in_exp and in_pred:
                    counts[0] += 1  # TP
                elif not in_exp and in_pred:
                    counts[1] += 1  # FP
                elif not in_exp and not in_pred:
                    counts[2] += 1  # TN
                else:
                    counts[3] += 1  # FN
    finally:
        engine.close()

    total = len(outcomes)
    status_acc = (sum(1 for c in outcomes if c.status_matched) / total) if total else 0.0
    rule_acc = (sum(1 for c in outcomes if c.rules_matched) / total) if total else 0.0

    per_policy = {
        rule_id: _compute_binary(c[0], c[1], c[2], c[3])
        for rule_id, c in rule_counts.items()
    }

    return LabelledEvalResult(
        dataset_id=dataset_id,
        disclaimer=disclaimer,
        generated_at_utc=datetime.now(timezone.utc),
        total_cases=total,
        status_accuracy=status_acc,
        exact_rule_set_accuracy=rule_acc,
        violation_detection=_compute_binary(v_tp, v_fp, v_tn, v_fn),
        per_policy=per_policy,
        status_confusion=confusion,
        cases=outcomes,
        environment=collect_environment_info(),
    )
