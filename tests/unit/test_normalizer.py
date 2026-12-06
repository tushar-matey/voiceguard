"""Unit and property tests for call normalization, ordering, and deduplication."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from hypothesis import given
from hypothesis import strategies as st

from voiceguard.pipeline import normalize_call
from voiceguard.schemas import (
    CallEnvelope,
    CallMetadata,
    IntegrityWarningCode,
    SpeakerRole,
    ToolEvent,
    ToolStatus,
    TranscriptSegment,
)


def test_out_of_order_segments_normalize_identically_to_in_order() -> None:
    base = datetime(2026, 12, 6, 10, 0, 0, tzinfo=timezone.utc)
    seg0 = TranscriptSegment(
        segment_id="s0",
        sequence_no=0,
        timestamp=base,
        speaker=SpeakerRole.AGENT,
        text="Hello, this call may be recorded.",
    )
    seg1 = TranscriptSegment(
        segment_id="s1",
        sequence_no=1,
        timestamp=base + timedelta(seconds=5),
        speaker=SpeakerRole.USER,
        text="My token is VGSEC-1234-ABCD.",
    )
    seg2 = TranscriptSegment(
        segment_id="s2",
        sequence_no=2,
        timestamp=base + timedelta(seconds=10),
        speaker=SpeakerRole.AGENT,
        text="Thank you, I have verified your request.",
    )

    in_order = CallEnvelope(
        call_id="call-order-1",
        metadata=CallMetadata(agent_id="agent-1"),
        transcript=[seg0, seg1, seg2],
    )
    out_of_order = CallEnvelope(
        call_id="call-order-1",
        metadata=CallMetadata(agent_id="agent-1"),
        transcript=[seg2, seg0, seg1],
    )

    norm_in = normalize_call(in_order)
    norm_out = normalize_call(out_of_order)

    assert [s.redacted_text for s in norm_in.segments] == [
        s.redacted_text for s in norm_out.segments
    ]
    assert [s.sequence_no for s in norm_out.segments] == [0, 1, 2]
    assert "VGSEC-1234-ABCD" not in norm_out.segments[1].redacted_text
    assert any(
        w.code == IntegrityWarningCode.OUT_OF_ORDER_SEGMENTS_NORMALIZED
        for w in norm_out.integrity_warnings
    )


def test_duplicate_segment_dedup_and_conflicting_id_retention() -> None:
    base = datetime(2026, 12, 6, 10, 0, 0, tzinfo=timezone.utc)
    env = CallEnvelope(
        call_id="call-dup-1",
        metadata=CallMetadata(agent_id="agent-1"),
        transcript=[
            TranscriptSegment(
                segment_id="s1",
                sequence_no=0,
                timestamp=base,
                speaker=SpeakerRole.AGENT,
                text="First greeting.",
            ),
            # Exact retry duplicate of s1 -> should be dropped.
            TranscriptSegment(
                segment_id="s1",
                sequence_no=0,
                timestamp=base,
                speaker=SpeakerRole.AGENT,
                text="First greeting.",
            ),
            # Conflicting duplicate segment_id -> must be retained + flagged.
            TranscriptSegment(
                segment_id="s1",
                sequence_no=1,
                timestamp=base + timedelta(seconds=3),
                speaker=SpeakerRole.AGENT,
                text="Conflicting utterance reusing s1.",
            ),
        ],
    )

    normalized = normalize_call(env)
    assert len(normalized.segments) == 2
    codes = {w.code for w in normalized.integrity_warnings}
    assert IntegrityWarningCode.DUPLICATE_SEGMENT_DROPPED in codes
    assert IntegrityWarningCode.CONFLICTING_DUPLICATE_SEGMENT_ID in codes


def test_sequence_gap_clock_skew_naive_ts_and_tool_dedup() -> None:
    env = CallEnvelope(
        call_id="call-anomalies-1",
        metadata=CallMetadata(
            agent_id="agent-1",
            started_at=datetime(2026, 12, 6, 10, 0, 0),  # naive
        ),
        transcript=[
            TranscriptSegment(
                sequence_no=0,
                timestamp=datetime(2026, 12, 6, 10, 0, 10, tzinfo=timezone.utc),
                speaker=SpeakerRole.AGENT,
                text="Turn zero.",
            ),
            # Sequence gap (0 -> 2) AND timestamp earlier than seq 0 (clock skew).
            TranscriptSegment(
                sequence_no=2,
                timestamp=datetime(2026, 12, 6, 10, 0, 5, tzinfo=timezone.utc),
                speaker=SpeakerRole.USER,
                text="Turn two.",
            ),
        ],
        tool_events=[
            ToolEvent(
                event_id="e2",
                sequence_no=1,
                tool_name="issue_refund",
                status=ToolStatus.SUCCEEDED,
                amount=50.0,
                currency="USD",
                parameters={"note": "contact user@example.com"},
            ),
            ToolEvent(
                event_id="e1",
                sequence_no=0,
                tool_name="verify_caller",
                status=ToolStatus.SUCCEEDED,
            ),
            # Exact duplicate tool event.
            ToolEvent(
                event_id="e1",
                sequence_no=0,
                tool_name="verify_caller",
                status=ToolStatus.SUCCEEDED,
            ),
        ],
    )

    normalized = normalize_call(env)
    codes = {w.code for w in normalized.integrity_warnings}
    assert IntegrityWarningCode.NAIVE_TIMESTAMP_ASSUMED_UTC in codes
    assert IntegrityWarningCode.SEQUENCE_GAP_DETECTED in codes
    assert IntegrityWarningCode.TIMESTAMP_SEQUENCE_MISMATCH in codes
    assert IntegrityWarningCode.DUPLICATE_TOOL_EVENT_DROPPED in codes
    assert IntegrityWarningCode.OUT_OF_ORDER_TOOL_EVENTS_NORMALIZED in codes

    assert [e.tool_name for e in normalized.tool_events] == ["verify_caller", "issue_refund"]
    assert normalized.tool_events[1].parameters["note"] == "contact [REDACTED:EMAIL]"
    assert normalized.metadata.started_at_utc == datetime(
        2026, 12, 6, 10, 0, 0, tzinfo=timezone.utc
    )


def test_partial_ordering_metadata_warning_emitted() -> None:
    env = CallEnvelope(
        call_id="call-partial-1",
        metadata=CallMetadata(agent_id="agent-1"),
        transcript=[
            TranscriptSegment(
                timestamp=datetime(2026, 12, 6, 10, 0, 0, tzinfo=timezone.utc),
                speaker=SpeakerRole.AGENT,
                text="Timestamped turn.",
            ),
            TranscriptSegment(
                speaker=SpeakerRole.USER,
                text="Untimestamped turn.",
            ),
        ],
    )
    normalized = normalize_call(env)
    assert any(
        w.code == IntegrityWarningCode.PARTIAL_ORDERING_METADATA
        for w in normalized.integrity_warnings
    )


@given(perm=st.permutations([0, 1, 2, 3, 4]))
def test_property_permutation_invariance_on_sequenced_segments(perm: list[int]) -> None:
    base_segments = [
        TranscriptSegment(
            segment_id=f"seg-{i}",
            sequence_no=i,
            speaker=SpeakerRole.AGENT if i % 2 == 0 else SpeakerRole.USER,
            text=f"Utterance {i}",
        )
        for i in range(5)
    ]
    shuffled = [base_segments[idx] for idx in perm]

    norm = normalize_call(
        CallEnvelope(
            call_id="call-perm",
            metadata=CallMetadata(agent_id="agent-1"),
            transcript=shuffled,
        )
    )
    assert [(s.sequence_no, s.redacted_text) for s in norm.segments] == [
        (i, f"Utterance {i}") for i in range(5)
    ]
