"""End-to-end call audit engine and invariant-preserving verdict aggregator."""

from __future__ import annotations

from dataclasses import dataclass

from voiceguard.evaluators.semantic import (
    OfflineHeuristicSemanticEvaluator,
    SafeSemanticRunner,
    SemanticEvaluator,
)
from voiceguard.pipeline.normalizer import normalize_call
from voiceguard.policies.synthetic_v1 import (
    PolicyRegistry,
    SyntheticPolicyConfig,
)
from voiceguard.schemas.audit import (
    SEVERITY_RANK,
    AuditStatus,
    AuditVerdict,
    EvaluatorSource,
    PolicyFinding,
    SemanticSignal,
    SemanticStatus,
    Severity,
)
from voiceguard.schemas.call_record import (
    CallEnvelope,
    IntegrityWarningCode,
    NormalizedCall,
)

_SEVERITY_WEIGHTS: dict[Severity, int] = {
    Severity.CRITICAL: 45,
    Severity.HIGH: 25,
    Severity.MEDIUM: 15,
    Severity.LOW: 5,
}

_SEVERE_INTEGRITY_WARNINGS = frozenset(
    {
        IntegrityWarningCode.CONFLICTING_DUPLICATE_SEGMENT_ID,
        IntegrityWarningCode.CONFLICTING_DUPLICATE_EVENT_ID,
    }
)


@dataclass(frozen=True, slots=True)
class AuditOutcome:
    """Combined normalized call record and immutable audit verdict."""

    normalized_call: NormalizedCall
    verdict: AuditVerdict


class AuditEngine:
    """Coordinates normalization, deterministic policy checks, and semantic fallback."""

    def __init__(
        self,
        *,
        policy_config: SyntheticPolicyConfig | None = None,
        semantic_evaluator: SemanticEvaluator | None = None,
        semantic_timeout_seconds: float | None = 1.0,
        always_run_semantic: bool = False,
        safe_confidence_threshold: float = 0.85,
    ) -> None:
        self._policy_registry = PolicyRegistry(config=policy_config)
        self._semantic_evaluator: SemanticEvaluator = (
            semantic_evaluator or OfflineHeuristicSemanticEvaluator()
        )
        self._semantic_runner = SafeSemanticRunner(
            self._semantic_evaluator,
            timeout_seconds=semantic_timeout_seconds,
        )
        self._always_run_semantic = always_run_semantic
        self._safe_confidence_threshold = safe_confidence_threshold

    def close(self) -> None:
        self._semantic_runner.close()

    def audit_envelope(self, envelope: CallEnvelope) -> AuditOutcome:
        """Normalize an incoming post-call envelope and produce its AuditVerdict."""

        normalized = normalize_call(envelope)
        verdict = self.audit_normalized(normalized)
        return AuditOutcome(normalized_call=normalized, verdict=verdict)

    def audit_normalized(self, normalized: NormalizedCall) -> AuditVerdict:
        """Evaluate an already-normalized call deterministically."""

        det_result = self._policy_registry.evaluate(normalized)
        findings: list[PolicyFinding] = list(det_result.findings)
        triggers = det_result.ambiguous_triggers

        if triggers or self._always_run_semantic:
            semantic_signal = self._semantic_runner.run(normalized, triggers)
        else:
            semantic_signal = SemanticSignal(
                status=SemanticStatus.NOT_RUN,
                evaluator_id=self._semantic_evaluator.evaluator_id,
                evaluator_version=self._semantic_evaluator.evaluator_version,
                model_version=self._semantic_evaluator.model_version,
                rationale="No ambiguity triggers detected; deterministic checks sufficient.",
                ambiguous_triggers=[],
            )

        if semantic_signal.status == SemanticStatus.FLAGGED:
            findings.append(
                PolicyFinding(
                    rule_id="SEM-001",
                    policy_version=det_result.policy_version,
                    evaluator_version=semantic_signal.evaluator_version,
                    source=EvaluatorSource.SEMANTIC,
                    severity=Severity.MEDIUM,
                    title="Semantic evaluator flagged potential context-dependent risk",
                    description=semantic_signal.rationale
                    or "Optional semantic evaluator flagged ambiguous call behavior.",
                    evidence=[
                        f"semantic_evaluator={semantic_signal.evaluator_id}",
                        f"model_version={semantic_signal.model_version or 'unspecified'}",
                        f"confidence={semantic_signal.confidence}",
                        f"triggers={','.join(semantic_signal.ambiguous_triggers) or 'none'}",
                    ],
                )
            )

        status = self._resolve_status(
            deterministic_findings=det_result.findings,
            semantic_signal=semantic_signal,
            ambiguous_triggers=triggers,
            normalized=normalized,
        )

        highest_severity: Severity | None = None
        if findings:
            highest_severity = max(
                (f.severity for f in findings),
                key=lambda s: SEVERITY_RANK[s],
            )

        risk_score = self._compute_risk_score(findings, status)

        return AuditVerdict(
            call_id=normalized.call_id,
            policy_version=det_result.policy_version,
            deterministic_evaluator_version=det_result.evaluator_version,
            payload_hash=normalized.payload_hash,
            status=status,
            highest_severity=highest_severity,
            risk_score=risk_score,
            findings=findings,
            semantic_signal=semantic_signal,
            integrity_warnings=normalized.integrity_warnings,
            redaction_count=len(normalized.redactions),
            replayed=False,
        )

    def _resolve_status(
        self,
        *,
        deterministic_findings: list[PolicyFinding],
        semantic_signal: SemanticSignal,
        ambiguous_triggers: list[str],
        normalized: NormalizedCall,
    ) -> AuditStatus:
        # Invariant: Deterministic violations can NEVER be downgraded by semantic SAFE.
        if deterministic_findings:
            return AuditStatus.AUDITED_VIOLATION

        has_severe_integrity = any(
            w.code in _SEVERE_INTEGRITY_WARNINGS for w in normalized.integrity_warnings
        )
        if has_severe_integrity:
            return AuditStatus.NEEDS_REVIEW

        if semantic_signal.status in {
            SemanticStatus.FLAGGED,
            SemanticStatus.UNCERTAIN,
            SemanticStatus.UNAVAILABLE,
        }:
            return AuditStatus.NEEDS_REVIEW

        if ambiguous_triggers:
            # Even if semantic returned SAFE, low confidence cannot auto-PASS.
            if (
                semantic_signal.status == SemanticStatus.SAFE
                and semantic_signal.confidence is not None
                and semantic_signal.confidence >= self._safe_confidence_threshold
            ):
                return AuditStatus.AUDITED_PASS
            return AuditStatus.NEEDS_REVIEW

        return AuditStatus.AUDITED_PASS

    @staticmethod
    def _compute_risk_score(findings: list[PolicyFinding], status: AuditStatus) -> int:
        raw = sum(_SEVERITY_WEIGHTS[f.severity] for f in findings)
        if status == AuditStatus.NEEDS_REVIEW:
            raw = max(raw, 20)
        return min(raw, 100)
