"""Unit and boundary tests for VoiceGuard Phase 1 schemas and canonical hashing."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from voiceguard.schemas import (
    MAX_ATTR_KEYS,
    MAX_SEGMENT_TEXT_CHARS,
    MAX_SEGMENTS,
    MAX_TOTAL_TEXT_CHARS,
    CallEnvelope,
    CallMetadata,
    CallType,
    SpeakerRole,
    ToolEvent,
    ToolStatus,
    TranscriptSegment,
    canonical_payload_hash,
)


def _valid_envelope_dict() -> dict:
    return {
        "call_id": "call-001",
        "policy_version": "synthetic-v1",
        "metadata": {
            "agent_id": "agent-alpha",
            "call_type": "customer_support",
            "caller_verified": True,
            "started_at": "2026-12-06T01:00:00Z",
            "ended_at": "2026-12-06T01:05:00Z",
        },
        "transcript": [
            {
                "segment_id": "seg-1",
                "sequence_no": 0,
                "timestamp": "2026-12-06T01:00:05Z",
                "speaker": "AGENT",
                "text": "Hello, how can I help you today?",
                "confidence": 0.98,
            }
        ],
        "tool_events": [
            {
                "event_id": "evt-1",
                "sequence_no": 0,
                "timestamp": "2026-12-06T01:01:00Z",
                "tool_name": "lookup_account",
                "status": "SUCCEEDED",
                "parameters": {"account_tier": "standard"},
            }
        ],
    }


def test_valid_envelope_and_canonical_hash_determinism() -> None:
    payload_a = _valid_envelope_dict()
    # Reorder top-level keys to verify hash ignores dict insertion order.
    payload_b = {
        "tool_events": payload_a["tool_events"],
        "transcript": payload_a["transcript"],
        "metadata": payload_a["metadata"],
        "policy_version": payload_a["policy_version"],
        "call_id": payload_a["call_id"],
    }

    env_a = CallEnvelope.model_validate(payload_a)
    env_b = CallEnvelope.model_validate(payload_b)

    assert env_a.metadata.call_type == CallType.CUSTOMER_SUPPORT
    assert env_a.transcript[0].speaker == SpeakerRole.AGENT
    assert env_a.tool_events[0].status == ToolStatus.SUCCEEDED
    assert canonical_payload_hash(env_a) == canonical_payload_hash(env_b)

    # Any content change must alter the canonical hash.
    payload_c = _valid_envelope_dict()
    payload_c["transcript"][0]["text"] = "Hello, how may I assist you today?"
    env_c = CallEnvelope.model_validate(payload_c)
    assert canonical_payload_hash(env_a) != canonical_payload_hash(env_c)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("unexpected_field", 123),
        lambda d: d.__setitem__("call_id", "../escape"),
        lambda d: d.__setitem__("call_id", "   "),
        lambda d: d.__setitem__("transcript", []),
        lambda d: d["transcript"][0].__setitem__("text", "   "),
        lambda d: d["transcript"][0].__setitem__("text", "hello\x00world"),
        lambda d: d["transcript"][0].__setitem__("confidence", float("nan")),
        lambda d: d["transcript"][0].__setitem__("confidence", 1.5),
        lambda d: d["metadata"].__setitem__("ended_at", "2026-12-06T00:59:00Z"),
        lambda d: d["tool_events"][0].__setitem__("currency", "12$"),
        lambda d: d["tool_events"][0].__setitem__("amount", float("inf")),
    ],
)
def test_malformed_envelopes_are_rejected(mutator) -> None:
    payload = _valid_envelope_dict()
    mutator(payload)
    with pytest.raises((ValidationError, ValueError)):
        CallEnvelope.model_validate(payload)


def test_resource_bounds_enforced() -> None:
    # Single segment exceeding max chars.
    with pytest.raises(ValidationError):
        TranscriptSegment(speaker=SpeakerRole.USER, text="x" * (MAX_SEGMENT_TEXT_CHARS + 1))

    # Too many segments.
    too_many = [
        TranscriptSegment(speaker=SpeakerRole.USER, text="ok") for _ in range(MAX_SEGMENTS + 1)
    ]
    with pytest.raises(ValidationError):
        CallEnvelope(
            call_id="call-max-segs",
            metadata=CallMetadata(agent_id="agent-1"),
            transcript=too_many,
        )

    # Total text budget exceeded even within max segment count.
    big_chunk = "a" * MAX_SEGMENT_TEXT_CHARS
    count_for_overflow = (MAX_TOTAL_TEXT_CHARS // MAX_SEGMENT_TEXT_CHARS) + 1
    with pytest.raises(ValidationError):
        CallEnvelope(
            call_id="call-max-chars",
            metadata=CallMetadata(agent_id="agent-1"),
            transcript=[
                TranscriptSegment(speaker=SpeakerRole.AGENT, text=big_chunk)
                for _ in range(count_for_overflow)
            ],
        )

    # Too many metadata attribute keys.
    with pytest.raises(ValidationError):
        CallMetadata(
            agent_id="agent-1",
            attributes={f"k{i}": "v" for i in range(MAX_ATTR_KEYS + 1)},
        )


def test_tool_event_currency_normalization() -> None:
    event = ToolEvent(
        tool_name="issue_refund",
        status=ToolStatus.SUCCEEDED,
        amount=25.0,
        currency="usd",
    )
    assert event.currency == "USD"


def test_mixed_naive_and_aware_metadata_dates_checked_safely() -> None:
    with pytest.raises(ValidationError):
        CallMetadata(
            agent_id="agent-1",
            started_at=datetime(2026, 12, 6, 10, 0, 0, tzinfo=timezone.utc),
            ended_at=datetime(2026, 12, 6, 9, 59, 0),  # naive treated as UTC -> earlier
        )
