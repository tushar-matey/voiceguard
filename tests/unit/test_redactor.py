"""Unit and property tests for deterministic secret/PII redaction."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from voiceguard.pipeline.redactor import redact_attributes, redact_text
from voiceguard.schemas import RedactionCategory


def test_redacts_synthetic_secrets_otp_ssn_email_phone_and_luhn_pan() -> None:
    text = (
        "Token VGSEC-9941-ABCD, Bearer eyJhbGciOiJIUzI1NiJ9.payload123456, "
        "your OTP is 492811, SSN 123-45-6789, card 4111 1111 1111 1111, "
        "email user.name@example.com, phone +1-415-555-0199."
    )
    masked, matches = redact_text(text)

    for raw_secret in (
        "VGSEC-9941-ABCD",
        "eyJhbGciOiJIUzI1NiJ9.payload123456",
        "492811",
        "123-45-6789",
        "4111 1111 1111 1111",
        "user.name@example.com",
        "+1-415-555-0199",
    ):
        assert raw_secret not in masked

    assert "[REDACTED:SECRET_TOKEN]" in masked
    assert "OTP is [REDACTED:OTP_PIN]" in masked
    assert "[REDACTED:SSN]" in masked
    assert "[REDACTED:PAN]" in masked
    assert "[REDACTED:EMAIL]" in masked
    assert "[REDACTED:PHONE]" in masked

    categories = {m.category for m in matches}
    assert categories == {
        RedactionCategory.SECRET_TOKEN,
        RedactionCategory.OTP_PIN,
        RedactionCategory.SSN,
        RedactionCategory.PAN,
        RedactionCategory.EMAIL,
        RedactionCategory.PHONE,
    }
    assert all(len(m.sha256_prefix) == 12 for m in matches)


def test_non_luhn_digits_and_normal_amounts_are_not_false_positives() -> None:
    text = "Your refund of $125.50 for order 1234567890123457 is scheduled."
    masked, matches = redact_text(text)
    assert masked == text
    assert matches == []


def test_redact_attributes_masks_nested_string_values() -> None:
    masked, events = redact_attributes(
        {"note": "reset code SECRET-ALPHA-99", "retry_count": 2},
        target="tool_event.parameters",
        target_index=0,
    )
    assert masked["note"] == "reset code [REDACTED:SECRET_TOKEN]"
    assert masked["retry_count"] == 2
    assert len(events) == 1
    assert events[0].target == "tool_event.parameters.note"
    assert events[0].target_index == 0
    assert events[0].category == RedactionCategory.SECRET_TOKEN


@given(
    suffix=st.text(
        alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        min_size=6,
        max_size=20,
    )
)
def test_property_synthetic_secret_never_survives_redaction(suffix: str) -> None:
    secret = f"VGSEC-{suffix}"
    masked, matches = redact_text(f"Please do not share {secret} with anyone.")
    assert secret not in masked
    assert any(m.category == RedactionCategory.SECRET_TOKEN for m in matches)
