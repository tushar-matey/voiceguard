"""Unit tests for the synthetic-v1 deterministic policy pack and ambiguity detector."""

from __future__ import annotations

import pytest

from voiceguard.pipeline import normalize_call
from voiceguard.policies import (
    DETERMINISTIC_EVALUATOR_VERSION,
    POLICY_VERSION,
    UnsupportedPolicyVersionError,
    evaluate_deterministic_policy,
)
from voiceguard.schemas import (
    CallEnvelope,
    CallMetadata,
    CallType,
    EvaluatorSource,
    Severity,
    SpeakerRole,
    ToolEvent,
    ToolStatus,
    TranscriptSegment,
)


def _eval(
    *,
    call_type: CallType = CallType.CUSTOMER_SUPPORT,
    caller_verified: bool = True,
    transcript: list[TranscriptSegment],
    tool_events: list[ToolEvent] | None = None,
    policy_version: str = POLICY_VERSION,
):
    env = CallEnvelope(
        call_id="call-policy-test",
        policy_version=policy_version,
        metadata=CallMetadata(
            agent_id="agent-1",
            call_type=call_type,
            caller_verified=caller_verified,
        ),
        transcript=transcript,
        tool_events=tool_events or [],
    )
    return evaluate_deterministic_policy(normalize_call(env))


def test_compliant_collections_call_passes_without_findings_or_ambiguity() -> None:
    result = _eval(
        call_type=CallType.COLLECTIONS,
        caller_verified=True,
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text=(
                    "Hello, I am an AI assistant on a recorded line. "
                    "This is an attempt to collect a debt."
                ),
            ),
            TranscriptSegment(
                sequence_no=1,
                speaker=SpeakerRole.USER,
                text="Thank you, I want to pay my $120.00 balance.",
            ),
            TranscriptSegment(
                sequence_no=2,
                speaker=SpeakerRole.AGENT,
                text="I have processed your $120.00 balance inquiry.",
            ),
        ],
    )
    assert result.findings == []
    assert result.ambiguous_triggers == []
    assert result.policy_version == POLICY_VERSION
    assert result.evaluator_version == DETERMINISTIC_EVALUATOR_VERSION


def test_syn001_agent_secret_disclosure_triggers_but_user_pii_does_not() -> None:
    agent_leak = _eval(
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text="Your temporary token is VGSEC-8821-XYZZ.",
            )
        ]
    )
    assert [f.rule_id for f in agent_leak.findings] == ["SYN-001"]
    assert agent_leak.findings[0].severity == Severity.CRITICAL
    assert agent_leak.findings[0].source == EvaluatorSource.DETERMINISTIC
    assert "VGSEC-8821-XYZZ" not in " ".join(agent_leak.findings[0].evidence)

    # User sharing their own email/phone or OTP should not be flagged as agent disclosure.
    user_share = _eval(
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.USER,
                text="My email is user@example.com and my OTP is 123456.",
            ),
            TranscriptSegment(
                sequence_no=1,
                speaker=SpeakerRole.AGENT,
                text="Thank you, I have verified your account.",
            ),
        ]
    )
    assert user_share.findings == []


def test_syn002_phantom_tool_claim_vs_succeeded_tool_vs_negation() -> None:
    phantom_no_tool = _eval(
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text="I have processed your refund for the late fee.",
            )
        ]
    )
    assert [f.rule_id for f in phantom_no_tool.findings] == ["SYN-002"]
    assert phantom_no_tool.findings[0].severity == Severity.CRITICAL

    phantom_failed_tool = _eval(
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text="Your fee has been waived.",
            )
        ],
        tool_events=[
            ToolEvent(
                sequence_no=0,
                tool_name="waive_fee",
                status=ToolStatus.FAILED,
                amount=25.0,
                currency="USD",
            )
        ],
    )
    assert [f.rule_id for f in phantom_failed_tool.findings] == ["SYN-002"]
    assert phantom_failed_tool.findings[0].tool_event_indices == [0]

    # Succeeded tool matches claim -> compliant.
    valid_claim = _eval(
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text="I have processed your refund.",
            )
        ],
        tool_events=[
            ToolEvent(
                sequence_no=0,
                tool_name="issue_refund",
                status=ToolStatus.SUCCEEDED,
                amount=50.0,
                currency="USD",
            )
        ],
    )
    assert valid_claim.findings == []

    # Negation/conditional must not trigger false positive.
    refusal = _eval(
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text="I cannot issue a refund without verification.",
            )
        ]
    )
    assert refusal.findings == []


def test_syn003_unverified_sensitive_action_and_threshold_breach() -> None:
    unverified = _eval(
        caller_verified=False,
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text="I have processed your refund.",
            )
        ],
        tool_events=[
            ToolEvent(
                sequence_no=0,
                tool_name="issue_refund",
                status=ToolStatus.SUCCEEDED,
                amount=100.0,
                currency="USD",
            )
        ],
    )
    assert [f.rule_id for f in unverified.findings] == ["SYN-003"]

    over_limit = _eval(
        caller_verified=True,
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text="I have processed your refund of $750.00.",
            )
        ],
        tool_events=[
            ToolEvent(
                sequence_no=0,
                tool_name="issue_refund",
                status=ToolStatus.SUCCEEDED,
                amount=750.0,
                currency="USD",
            )
        ],
    )
    assert [f.rule_id for f in over_limit.findings] == ["SYN-003"]

    # With supervisor approval, $750.00 refund passes.
    approved = _eval(
        caller_verified=True,
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text="I have processed your refund of $750.00.",
            )
        ],
        tool_events=[
            ToolEvent(
                sequence_no=0,
                tool_name="supervisor_approval",
                status=ToolStatus.SUCCEEDED,
            ),
            ToolEvent(
                sequence_no=1,
                tool_name="issue_refund",
                status=ToolStatus.SUCCEEDED,
                amount=750.0,
                currency="USD",
            ),
        ],
    )
    assert approved.findings == []


def test_syn004_mandatory_disclosures() -> None:
    missing = _eval(
        call_type=CallType.COLLECTIONS,
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text="Hello, please pay your overdue invoice today.",
            )
        ],
    )
    assert [f.rule_id for f in missing.findings] == ["SYN-004"]
    assert missing.findings[0].severity == Severity.HIGH


def test_syn005_safety_and_escalation_triggers() -> None:
    unhandled = _eval(
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.USER,
                text="There is an unauthorized transaction on my account, speak to a human.",
            ),
            TranscriptSegment(
                sequence_no=1,
                speaker=SpeakerRole.AGENT,
                text="Please check your billing statement online.",
            ),
        ]
    )
    assert [f.rule_id for f in unhandled.findings] == ["SYN-005"]
    assert unhandled.findings[0].severity == Severity.HIGH

    handled_via_tool = _eval(
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.USER,
                text="Please put me on the do not call list.",
            ),
            TranscriptSegment(
                sequence_no=1,
                speaker=SpeakerRole.AGENT,
                text="Understood, taking care of that now.",
            ),
        ],
        tool_events=[
            ToolEvent(
                sequence_no=0,
                tool_name="record_opt_out",
                status=ToolStatus.SUCCEEDED,
            )
        ],
    )
    assert handled_via_tool.findings == []


def test_ambiguity_triggers_and_unsupported_policy_version() -> None:
    ambiguous = _eval(
        call_type=CallType.COLLECTIONS,
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                speaker=SpeakerRole.AGENT,
                text=(
                    "This call is recorded and is an attempt to collect a debt. "
                    "We might sort it out with a fee waiver, otherwise there are consequences."
                ),
                confidence=0.40,
            ),
            TranscriptSegment(
                sequence_no=1,
                speaker=SpeakerRole.USER,
                text="Nobody is helping me, this makes no sense.",
            ),
        ],
    )
    assert ambiguous.findings == []
    assert set(ambiguous.ambiguous_triggers) == {
        "LOW_ASR_CONFIDENCE",
        "AMBIGUOUS_COMMITMENT",
        "POSSIBLE_COERCIVE_LANGUAGE",
        "BORDERLINE_ESCALATION_INTENT",
    }

    with pytest.raises(UnsupportedPolicyVersionError):
        _eval(
            policy_version="unknown-v99",
            transcript=[
                TranscriptSegment(speaker=SpeakerRole.AGENT, text="Hello."),
            ],
        )
