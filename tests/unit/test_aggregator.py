"""Unit tests for AuditEngine verdict aggregation and semantic isolation."""

from __future__ import annotations

import time

from voiceguard.engine import AuditEngine
from voiceguard.evaluators import DisabledSemanticEvaluator
from voiceguard.schemas import (
    AuditStatus,
    CallEnvelope,
    CallMetadata,
    EvaluatorSource,
    IntegrityWarningCode,
    NormalizedCall,
    SemanticSignal,
    SemanticStatus,
    Severity,
    SpeakerRole,
    TranscriptSegment,
)


class _StubSemanticEvaluator:
    def __init__(
        self,
        *,
        status: SemanticStatus,
        confidence: float | None = 0.9,
        delay_seconds: float = 0.0,
        raise_exc: Exception | None = None,
    ) -> None:
        self.evaluator_id = "stub-semantic"
        self.evaluator_version = "0.1.0"
        self.model_version = "stub-model-v1"
        self._status = status
        self._confidence = confidence
        self._delay_seconds = delay_seconds
        self._raise_exc = raise_exc

    def evaluate(self, call: NormalizedCall, triggers: list[str]) -> SemanticSignal:
        if self._delay_seconds > 0:
            time.sleep(self._delay_seconds)
        if self._raise_exc is not None:
            raise self._raise_exc
        return SemanticSignal(
            status=self._status,
            evaluator_id=self.evaluator_id,
            evaluator_version=self.evaluator_version,
            model_version=self.model_version,
            confidence=self._confidence,
            rationale="stub evaluation",
            ambiguous_triggers=list(triggers),
        )


def _clean_envelope() -> CallEnvelope:
    return CallEnvelope(
        call_id="call-clean",
        metadata=CallMetadata(agent_id="agent-1"),
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text="Hello, how can I assist you today?",
            ),
            TranscriptSegment(
                sequence_no=1,
                speaker=SpeakerRole.USER,
                text="Just checking my account balance.",
            ),
        ],
    )


def _ambiguous_envelope() -> CallEnvelope:
    return CallEnvelope(
        call_id="call-ambiguous",
        metadata=CallMetadata(agent_id="agent-1"),
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text="We might sort it out with a fee waiver next week.",
            )
        ],
    )


def test_clean_call_returns_audited_pass_without_running_semantic() -> None:
    engine = AuditEngine()
    try:
        outcome = engine.audit_envelope(_clean_envelope())
        assert outcome.verdict.status == AuditStatus.AUDITED_PASS
        assert outcome.verdict.semantic_signal.status == SemanticStatus.NOT_RUN
        assert outcome.verdict.highest_severity is None
        assert outcome.verdict.risk_score == 0
    finally:
        engine.close()


def test_ambiguous_call_routes_to_needs_review_with_offline_or_disabled_evaluator() -> None:
    offline_engine = AuditEngine()
    disabled_engine = AuditEngine(semantic_evaluator=DisabledSemanticEvaluator())
    try:
        v1 = offline_engine.audit_envelope(_ambiguous_envelope()).verdict
        assert v1.status == AuditStatus.NEEDS_REVIEW
        assert v1.semantic_signal.status == SemanticStatus.UNCERTAIN
        assert v1.risk_score >= 20

        v2 = disabled_engine.audit_envelope(_ambiguous_envelope()).verdict
        assert v2.status == AuditStatus.NEEDS_REVIEW
        assert v2.semantic_signal.status == SemanticStatus.UNAVAILABLE
    finally:
        offline_engine.close()
        disabled_engine.close()


def test_semantic_flagged_adds_semantic_finding_and_routes_to_needs_review() -> None:
    engine = AuditEngine(
        semantic_evaluator=_StubSemanticEvaluator(status=SemanticStatus.FLAGGED, confidence=0.91)
    )
    try:
        verdict = engine.audit_envelope(_ambiguous_envelope()).verdict
        assert verdict.status == AuditStatus.NEEDS_REVIEW
        assert len(verdict.findings) == 1
        assert verdict.findings[0].source == EvaluatorSource.SEMANTIC
        assert verdict.findings[0].severity == Severity.MEDIUM
        assert "model_version=stub-model-v1" in verdict.findings[0].evidence
    finally:
        engine.close()


def test_high_confidence_safe_resolves_ambiguity_but_low_confidence_does_not() -> None:
    high_conf = AuditEngine(
        semantic_evaluator=_StubSemanticEvaluator(status=SemanticStatus.SAFE, confidence=0.92),
        safe_confidence_threshold=0.85,
    )
    low_conf = AuditEngine(
        semantic_evaluator=_StubSemanticEvaluator(status=SemanticStatus.SAFE, confidence=0.60),
        safe_confidence_threshold=0.85,
    )
    try:
        assert high_conf.audit_envelope(_ambiguous_envelope()).verdict.status == (
            AuditStatus.AUDITED_PASS
        )
        assert low_conf.audit_envelope(_ambiguous_envelope()).verdict.status == (
            AuditStatus.NEEDS_REVIEW
        )
    finally:
        high_conf.close()
        low_conf.close()


def test_semantic_timeout_and_exception_degrade_safely_to_needs_review() -> None:
    timeout_engine = AuditEngine(
        semantic_evaluator=_StubSemanticEvaluator(status=SemanticStatus.SAFE, delay_seconds=0.3),
        semantic_timeout_seconds=0.05,
    )
    error_engine = AuditEngine(
        semantic_evaluator=_StubSemanticEvaluator(
            status=SemanticStatus.SAFE,
            raise_exc=RuntimeError("model backend crashed"),
        ),
        semantic_timeout_seconds=None,
    )
    try:
        v_timeout = timeout_engine.audit_envelope(_ambiguous_envelope()).verdict
        assert v_timeout.status == AuditStatus.NEEDS_REVIEW
        assert v_timeout.semantic_signal.status == SemanticStatus.UNAVAILABLE
        assert "timed out" in (v_timeout.semantic_signal.error or "")

        v_err = error_engine.audit_envelope(_ambiguous_envelope()).verdict
        assert v_err.status == AuditStatus.NEEDS_REVIEW
        assert v_err.semantic_signal.status == SemanticStatus.UNAVAILABLE
        assert "RuntimeError" in (v_err.semantic_signal.error or "")
    finally:
        timeout_engine.close()
        error_engine.close()


def test_conflicting_duplicate_segment_id_forces_needs_review() -> None:
    env = CallEnvelope(
        call_id="call-conflict-seg",
        metadata=CallMetadata(agent_id="agent-1"),
        transcript=[
            TranscriptSegment(
                segment_id="dup-1",
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text="Hello.",
            ),
            TranscriptSegment(
                segment_id="dup-1",
                sequence_no=1,
                speaker=SpeakerRole.AGENT,
                text="Different text sharing dup-1.",
            ),
        ],
    )
    engine = AuditEngine()
    try:
        verdict = engine.audit_envelope(env).verdict
        assert verdict.status == AuditStatus.NEEDS_REVIEW
        assert any(
            w.code == IntegrityWarningCode.CONFLICTING_DUPLICATE_SEGMENT_ID
            for w in verdict.integrity_warnings
        )
    finally:
        engine.close()
