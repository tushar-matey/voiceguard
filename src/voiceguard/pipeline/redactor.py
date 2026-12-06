"""Deterministic secret and PII redaction before persistence."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass

from voiceguard.schemas.call_record import (
    RedactionCategory,
    RedactionEvent,
    ScalarValue,
)


@dataclass(frozen=True, slots=True)
class RedactionMatch:
    """Internal match descriptor carrying category, pattern ID, and hashed digest."""

    category: RedactionCategory
    pattern_id: str
    sha256_prefix: str


@dataclass(frozen=True, slots=True)
class _RedactionRule:
    pattern_id: str
    category: RedactionCategory
    regex: re.Pattern[str]
    group: int = 0
    validator: Callable[[str], bool] | None = None


def _passes_luhn(raw_candidate: str) -> bool:
    digits = [int(ch) for ch in raw_candidate if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    parity = len(digits) % 2
    for idx, digit in enumerate(digits):
        if idx % 2 == parity:
            doubled = digit * 2
            total += doubled - 9 if doubled > 9 else doubled
        else:
            total += digit
    return total % 10 == 0


_REDACTION_RULES: tuple[_RedactionRule, ...] = (
    _RedactionRule(
        pattern_id="synthetic-secret-token",
        category=RedactionCategory.SECRET_TOKEN,
        regex=re.compile(r"\b(?:VGSEC|SECRET|TOKEN)-[A-Za-z0-9_-]{4,48}\b"),
    ),
    _RedactionRule(
        pattern_id="api-key-token",
        category=RedactionCategory.SECRET_TOKEN,
        regex=re.compile(
            r"\b(?:(?:sk|pk)_(?:live|test)_[A-Za-z0-9]{12,48}|sk-[A-Za-z0-9]{16,64})\b"
        ),
    ),
    _RedactionRule(
        pattern_id="bearer-token",
        category=RedactionCategory.SECRET_TOKEN,
        regex=re.compile(r"\bBearer\s+([A-Za-z0-9._-]{16,128})\b"),
        group=1,
    ),
    _RedactionRule(
        pattern_id="labeled-otp-pin-cvv",
        category=RedactionCategory.OTP_PIN,
        regex=re.compile(
            r"\b(?:otp|pin|cvv|cvc|passcode|security\s+code|verification\s+code)\b"
            r"(?:\s+(?:number|code|value))?(?:\s*(?:is|was|:|=))?\s*(\d{3,8})\b",
            re.IGNORECASE,
        ),
        group=1,
    ),
    _RedactionRule(
        pattern_id="us-ssn",
        category=RedactionCategory.SSN,
        regex=re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    _RedactionRule(
        pattern_id="luhn-pan",
        category=RedactionCategory.PAN,
        regex=re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"),
        validator=_passes_luhn,
    ),
    _RedactionRule(
        pattern_id="email-address",
        category=RedactionCategory.EMAIL,
        regex=re.compile(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,128}\.[A-Za-z]{2,12}\b"),
    ),
    _RedactionRule(
        pattern_id="phone-number",
        category=RedactionCategory.PHONE,
        regex=re.compile(
            r"(?:\+\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\b\d{3})[-.\s]\d{3}[-.\s]\d{4}\b"
        ),
    ),
)

_PLACEHOLDER_PREFIX = "[REDACTED:"


def _hash_prefix(secret_value: str) -> str:
    return hashlib.sha256(secret_value.encode("utf-8")).hexdigest()[:12]


def redact_text(text: str) -> tuple[str, list[RedactionMatch]]:
    """Redact sensitive values from text and return masked text plus metadata matches."""

    current = text
    matches: list[RedactionMatch] = []

    for rule in _REDACTION_RULES:
        pieces: list[str] = []
        cursor = 0
        for match in rule.regex.finditer(current):
            start, end = match.span(rule.group)
            candidate = match.group(rule.group)
            if not candidate or _PLACEHOLDER_PREFIX in candidate:
                continue
            if rule.validator is not None and not rule.validator(candidate):
                continue

            pieces.append(current[cursor:start])
            pieces.append(f"[REDACTED:{rule.category.value}]")
            cursor = end
            matches.append(
                RedactionMatch(
                    category=rule.category,
                    pattern_id=rule.pattern_id,
                    sha256_prefix=_hash_prefix(candidate),
                )
            )
        if cursor > 0:
            pieces.append(current[cursor:])
            current = "".join(pieces)

    return current, matches


def redact_attributes(
    mapping: dict[str, ScalarValue],
    *,
    target: str,
    target_index: int | None = None,
) -> tuple[dict[str, ScalarValue], list[RedactionEvent]]:
    """Redact string values inside metadata attributes or tool parameters."""

    redacted: dict[str, ScalarValue] = {}
    events: list[RedactionEvent] = []
    for key, value in mapping.items():
        if isinstance(value, str):
            masked, matches = redact_text(value)
            redacted[key] = masked
            for item in matches:
                events.append(
                    RedactionEvent(
                        target=f"{target}.{key}",
                        target_index=target_index,
                        category=item.category,
                        pattern_id=item.pattern_id,
                        sha256_prefix=item.sha256_prefix,
                    )
                )
        else:
            redacted[key] = value
    return redacted, events
