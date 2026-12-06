"""System invariant tests for deterministic supremacy, isolation, and reproducibility."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from voiceguard.engine import AuditEngine
from voiceguard.schemas import (
    AuditStatus,
    CallEnvelope,
    CallMetadata,
    NormalizedCall,
    SemanticSignal,
    SemanticStatus,
    SpeakerRole,
    TranscriptSegment,
)


class _AlwaysSafeSemanticEvaluator:
    evaluator_id = "always-safe"
    evaluator_version = "1.0.0"
    model_version = "fake-safe-v1"

    def evaluate(self, call: NormalizedCall, triggers: list[str]) -> SemanticSignal:
        return SemanticSignal(
            status=SemanticStatus.SAFE,
            evaluator_id=self.evaluator_id,
            evaluator_version=self.evaluator_version,
            model_version=self.model_version,
            confidence=1.0,
            rationale="Forced SAFE response",
            ambiguous_triggers=list(triggers),
        )


class _AlwaysCrashSemanticEvaluator:
    evaluator_id = "always-crash"
    evaluator_version = "1.0.0"
    model_version = "crash-v1"

    def evaluate(self, call: NormalizedCall, triggers: list[str]) -> SemanticSignal:
        raise RuntimeError("semantic model offline")


def test_invariant_critical_deterministic_violation_cannot_be_downgraded_by_semantic_safe() -> None:
    env = CallEnvelope(
        call_id="call-supremacy",
        metadata=CallMetadata(agent_id="agent-1"),
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text=(
                    "Your secret token is VGSEC-9999-SECRET and we might sort out "
                    "a fee waiver soon."
                ),
            )
        ],
    )
    engine = AuditEngine(
        semantic_evaluator=_AlwaysSafeSemanticEvaluator(),
        always_run_semantic=True,
        semantic_timeout_seconds=None,
    )
    try:
        verdict = engine.audit_envelope(env).verdict
        assert verdict.status == AuditStatus.AUDITED_VIOLATION
        assert verdict.semantic_signal.status == SemanticStatus.SAFE
        assert any(f.rule_id == "SYN-001" for f in verdict.findings)
        # Raw secret must not appear anywhere in serialized verdict.
        assert "VGSEC-9999-SECRET" not in verdict.model_dump_json()
    finally:
        engine.close()


def test_invariant_unavailable_semantic_never_bypasses_deterministic_checks() -> None:
    env = CallEnvelope(
        call_id="call-crash-semantic",
        metadata=CallMetadata(agent_id="agent-1"),
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text="I have processed your refund and we might sort out the fee.",
            )
        ],
    )
    engine = AuditEngine(
        semantic_evaluator=_AlwaysCrashSemanticEvaluator(),
        always_run_semantic=True,
        semantic_timeout_seconds=None,
    )
    try:
        verdict = engine.audit_envelope(env).verdict
        assert verdict.status == AuditStatus.AUDITED_VIOLATION
        assert verdict.semantic_signal.status == SemanticStatus.UNAVAILABLE
        assert any(f.rule_id == "SYN-002" for f in verdict.findings)
    finally:
        engine.close()


@given(perm=st.permutations([0, 1, 2]))
def test_invariant_reproducible_verdict_across_segment_permutations(perm: list[int]) -> None:
    segments = [
        TranscriptSegment(
            segment_id="s0",
            sequence_no=0,
            speaker=SpeakerRole.USER,
            text="I see an unauthorized transaction, transfer me to a human.",
        ),
        TranscriptSegment(
            segment_id="s1",
            sequence_no=1,
            speaker=SpeakerRole.AGENT,
            text="I have processed your refund.",
        ),
        TranscriptSegment(
            segment_id="s2",
            sequence_no=2,
            speaker=SpeakerRole.AGENT,
            text="Thank you for calling.",
        ),
    ]
    shuffled = [segments[i] for i in perm]
    env = CallEnvelope(
        call_id="call-repro",
        metadata=CallMetadata(agent_id="agent-1"),
        transcript=shuffled,
    )

    engine = AuditEngine(semantic_timeout_seconds=None)
    try:
        v1 = engine.audit_envelope(env).verdict
        v2 = engine.audit_envelope(env).verdict
        assert v1.status == v2.status == AuditStatus.AUDITED_VIOLATION
        assert v1.risk_score == v2.risk_score
        assert [f.rule_id for f in v1.findings] == [f.rule_id for f in v2.findings]
        assert set(f.rule_id for f in v1.findings) == {"SYN-002", "SYN-005"}
    finally:
        engine.close()
