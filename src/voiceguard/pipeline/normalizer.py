"""Deterministic normalization, deduplication, and ordering for post-call envelopes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol, TypeVar

from voiceguard.pipeline.redactor import redact_attributes, redact_text
from voiceguard.schemas.call_record import (
    CallEnvelope,
    IntegrityWarning,
    IntegrityWarningCode,
    NormalizedCall,
    NormalizedMetadata,
    NormalizedSegment,
    NormalizedToolEvent,
    RedactionEvent,
    SpeakerRole,
    ToolEvent,
    TranscriptSegment,
    canonical_payload_hash,
)

_MAX_UTC = datetime.max.replace(tzinfo=timezone.utc)
_LARGE_SEQ = 10_000_000


class _TimedItem(Protocol):
    ingest_index: int
    sequence_no: int | None
    timestamp_utc: datetime | None


_TimedT = TypeVar("_TimedT", bound=_TimedItem)


def _to_utc(
    dt: datetime | None,
    warning_counts: dict[IntegrityWarningCode, int],
) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        warning_counts[IntegrityWarningCode.NAIVE_TIMESTAMP_ASSUMED_UTC] = (
            warning_counts.get(IntegrityWarningCode.NAIVE_TIMESTAMP_ASSUMED_UTC, 0) + 1
        )
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _add_warning(
    warning_counts: dict[IntegrityWarningCode, int],
    code: IntegrityWarningCode,
    increment: int = 1,
) -> None:
    warning_counts[code] = warning_counts.get(code, 0) + increment


@dataclass(slots=True)
class _PreparedSegment:
    ingest_index: int
    segment_id: str | None
    sequence_no: int | None
    timestamp_utc: datetime | None
    speaker: SpeakerRole
    text: str
    confidence: float | None


@dataclass(slots=True)
class _PreparedToolEvent:
    ingest_index: int
    event_id: str | None
    sequence_no: int | None
    timestamp_utc: datetime | None
    event: ToolEvent


def _deduplicate_segments(
    segments: list[TranscriptSegment],
    warning_counts: dict[IntegrityWarningCode, int],
) -> list[_PreparedSegment]:
    seen_by_id: dict[str, tuple[SpeakerRole, str, datetime | None, int | None]] = {}
    seen_no_id: set[tuple[int | None, datetime | None, SpeakerRole, str]] = set()
    prepared: list[_PreparedSegment] = []

    for idx, seg in enumerate(segments):
        ts_utc = _to_utc(seg.timestamp, warning_counts)
        if seg.segment_id is not None:
            sig = (seg.speaker, seg.text, ts_utc, seg.sequence_no)
            if seg.segment_id in seen_by_id:
                if seen_by_id[seg.segment_id] == sig:
                    _add_warning(warning_counts, IntegrityWarningCode.DUPLICATE_SEGMENT_DROPPED)
                    continue
                # Conflicting payload for the same segment_id must never be silently dropped.
                _add_warning(warning_counts, IntegrityWarningCode.CONFLICTING_DUPLICATE_SEGMENT_ID)
            else:
                seen_by_id[seg.segment_id] = sig
        elif seg.sequence_no is not None or ts_utc is not None:
            anon_sig = (seg.sequence_no, ts_utc, seg.speaker, seg.text)
            if anon_sig in seen_no_id:
                _add_warning(warning_counts, IntegrityWarningCode.DUPLICATE_SEGMENT_DROPPED)
                continue
            seen_no_id.add(anon_sig)

        prepared.append(
            _PreparedSegment(
                ingest_index=idx,
                segment_id=seg.segment_id,
                sequence_no=seg.sequence_no,
                timestamp_utc=ts_utc,
                speaker=seg.speaker,
                text=seg.text,
                confidence=seg.confidence,
            )
        )
    return prepared


def _deduplicate_tool_events(
    events: list[ToolEvent],
    warning_counts: dict[IntegrityWarningCode, int],
) -> list[_PreparedToolEvent]:
    seen_by_id: dict[str, str] = {}
    seen_no_id: set[str] = set()
    prepared: list[_PreparedToolEvent] = []

    for idx, ev in enumerate(events):
        ts_utc = _to_utc(ev.timestamp, warning_counts)
        fingerprint = (
            f"{ev.sequence_no}|{ts_utc.isoformat() if ts_utc else None}|"
            f"{ev.tool_name}|{ev.status.value}|{ev.amount}|{ev.currency}|"
            f"{sorted(ev.parameters.items())}"
        )
        if ev.event_id is not None:
            if ev.event_id in seen_by_id:
                if seen_by_id[ev.event_id] == fingerprint:
                    _add_warning(warning_counts, IntegrityWarningCode.DUPLICATE_TOOL_EVENT_DROPPED)
                    continue
                _add_warning(warning_counts, IntegrityWarningCode.CONFLICTING_DUPLICATE_EVENT_ID)
            else:
                seen_by_id[ev.event_id] = fingerprint
        elif ev.sequence_no is not None or ts_utc is not None:
            if fingerprint in seen_no_id:
                _add_warning(warning_counts, IntegrityWarningCode.DUPLICATE_TOOL_EVENT_DROPPED)
                continue
            seen_no_id.add(fingerprint)

        prepared.append(
            _PreparedToolEvent(
                ingest_index=idx,
                event_id=ev.event_id,
                sequence_no=ev.sequence_no,
                timestamp_utc=ts_utc,
                event=ev,
            )
        )
    return prepared


def _order_items(
    items: list[_TimedT],
    *,
    warning_counts: dict[IntegrityWarningCode, int],
    out_of_order_code: IntegrityWarningCode,
) -> list[_TimedT]:
    if not items:
        return []

    all_have_seq = all(item.sequence_no is not None for item in items)
    all_have_ts = all(item.timestamp_utc is not None for item in items)

    if all_have_seq:
        ordered = sorted(items, key=lambda x: (x.sequence_no or 0, x.ingest_index))
        _check_sequence_anomalies(ordered, warning_counts)
    elif all_have_ts:
        ordered = sorted(
            items,
            key=lambda x: (
                x.timestamp_utc or _MAX_UTC,
                x.sequence_no if x.sequence_no is not None else _LARGE_SEQ,
                x.ingest_index,
            ),
        )
    else:
        if any(item.sequence_no is not None or item.timestamp_utc is not None for item in items):
            _add_warning(warning_counts, IntegrityWarningCode.PARTIAL_ORDERING_METADATA)
        ordered = sorted(
            items,
            key=lambda x: (
                0 if x.timestamp_utc is not None else 1,
                x.timestamp_utc or _MAX_UTC,
                x.sequence_no if x.sequence_no is not None else _LARGE_SEQ,
                x.ingest_index,
            ),
        )

    if [item.ingest_index for item in ordered] != sorted(item.ingest_index for item in ordered):
        _add_warning(warning_counts, out_of_order_code)

    return ordered


def _check_sequence_anomalies(
    ordered: list[_TimedT],
    warning_counts: dict[IntegrityWarningCode, int],
) -> None:
    prev_seq: int | None = None
    prev_ts: datetime | None = None
    for item in ordered:
        seq = item.sequence_no
        ts = item.timestamp_utc
        if prev_seq is not None and seq is not None and seq - prev_seq > 1:
            _add_warning(warning_counts, IntegrityWarningCode.SEQUENCE_GAP_DETECTED)
        if prev_ts is not None and ts is not None and ts < prev_ts:
            _add_warning(warning_counts, IntegrityWarningCode.TIMESTAMP_SEQUENCE_MISMATCH)
        if seq is not None:
            prev_seq = seq
        if ts is not None:
            prev_ts = ts


_WARNING_MESSAGES: dict[IntegrityWarningCode, str] = {
    IntegrityWarningCode.NAIVE_TIMESTAMP_ASSUMED_UTC: (
        "One or more timestamps lacked timezone offsets and were normalized as UTC."
    ),
    IntegrityWarningCode.DUPLICATE_SEGMENT_DROPPED: (
        "Exact duplicate transcript segments were deduplicated."
    ),
    IntegrityWarningCode.CONFLICTING_DUPLICATE_SEGMENT_ID: (
        "Multiple transcript segments shared the same segment_id with differing content; "
        "all variants were retained."
    ),
    IntegrityWarningCode.DUPLICATE_TOOL_EVENT_DROPPED: (
        "Exact duplicate tool events were deduplicated."
    ),
    IntegrityWarningCode.CONFLICTING_DUPLICATE_EVENT_ID: (
        "Multiple tool events shared the same event_id with differing content; "
        "all variants were retained."
    ),
    IntegrityWarningCode.OUT_OF_ORDER_SEGMENTS_NORMALIZED: (
        "Transcript segments arrived out of order and were sorted deterministically."
    ),
    IntegrityWarningCode.OUT_OF_ORDER_TOOL_EVENTS_NORMALIZED: (
        "Tool events arrived out of order and were sorted deterministically."
    ),
    IntegrityWarningCode.SEQUENCE_GAP_DETECTED: (
        "Gaps detected in sequence_no numbering."
    ),
    IntegrityWarningCode.TIMESTAMP_SEQUENCE_MISMATCH: (
        "Timestamps decreased across increasing sequence_no values (clock skew)."
    ),
    IntegrityWarningCode.PARTIAL_ORDERING_METADATA: (
        "Only partial timestamp/sequence_no metadata was present; fallback ordering applied."
    ),
}


def normalize_call(envelope: CallEnvelope) -> NormalizedCall:
    """Normalize ordering, deduplicate exact retries, and redact secrets before persistence."""

    warning_counts: dict[IntegrityWarningCode, int] = {}
    redactions: list[RedactionEvent] = []

    payload_hash = canonical_payload_hash(envelope)

    started_utc = _to_utc(envelope.metadata.started_at, warning_counts)
    ended_utc = _to_utc(envelope.metadata.ended_at, warning_counts)
    redacted_attrs, attr_redactions = redact_attributes(
        envelope.metadata.attributes,
        target="metadata.attributes",
    )
    redactions.extend(attr_redactions)

    normalized_metadata = NormalizedMetadata(
        agent_id=envelope.metadata.agent_id,
        call_type=envelope.metadata.call_type,
        caller_verified=envelope.metadata.caller_verified,
        started_at_utc=started_utc,
        ended_at_utc=ended_utc,
        channel=envelope.metadata.channel,
        locale=envelope.metadata.locale,
        attributes=redacted_attrs,
    )

    prepared_segments = _deduplicate_segments(envelope.transcript, warning_counts)
    ordered_segments: list[_PreparedSegment] = _order_items(
        prepared_segments,
        warning_counts=warning_counts,
        out_of_order_code=IntegrityWarningCode.OUT_OF_ORDER_SEGMENTS_NORMALIZED,
    )

    normalized_segments: list[NormalizedSegment] = []
    for norm_idx, seg in enumerate(ordered_segments):
        masked_text, text_matches = redact_text(seg.text)
        for match in text_matches:
            redactions.append(
                RedactionEvent(
                    target="segment",
                    target_index=norm_idx,
                    category=match.category,
                    pattern_id=match.pattern_id,
                    sha256_prefix=match.sha256_prefix,
                )
            )
        normalized_segments.append(
            NormalizedSegment(
                normalized_index=norm_idx,
                ingest_index=seg.ingest_index,
                segment_id=seg.segment_id,
                sequence_no=seg.sequence_no,
                timestamp_utc=seg.timestamp_utc,
                speaker=seg.speaker,
                redacted_text=masked_text,
                confidence=seg.confidence,
            )
        )

    prepared_events = _deduplicate_tool_events(envelope.tool_events, warning_counts)
    ordered_events: list[_PreparedToolEvent] = _order_items(
        prepared_events,
        warning_counts=warning_counts,
        out_of_order_code=IntegrityWarningCode.OUT_OF_ORDER_TOOL_EVENTS_NORMALIZED,
    )

    normalized_events: list[NormalizedToolEvent] = []
    for norm_idx, item in enumerate(ordered_events):
        ev = item.event
        redacted_params, param_redactions = redact_attributes(
            ev.parameters,
            target="tool_event.parameters",
            target_index=norm_idx,
        )
        redactions.extend(param_redactions)
        normalized_events.append(
            NormalizedToolEvent(
                normalized_index=norm_idx,
                ingest_index=item.ingest_index,
                event_id=ev.event_id,
                sequence_no=ev.sequence_no,
                timestamp_utc=item.timestamp_utc,
                tool_name=ev.tool_name,
                status=ev.status,
                amount=ev.amount,
                currency=ev.currency,
                parameters=redacted_params,
            )
        )

    integrity_warnings = [
        IntegrityWarning(
            code=code,
            message=_WARNING_MESSAGES[code],
            count=count,
        )
        for code, count in warning_counts.items()
    ]

    return NormalizedCall(
        call_id=envelope.call_id,
        policy_version=envelope.policy_version,
        payload_hash=payload_hash,
        metadata=normalized_metadata,
        segments=normalized_segments,
        tool_events=normalized_events,
        redactions=redactions,
        integrity_warnings=integrity_warnings,
    )
