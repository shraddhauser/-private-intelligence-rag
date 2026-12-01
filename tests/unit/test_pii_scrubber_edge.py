"""Edge cases for the PII scrubber."""

import pytest


def test_same_entity_twice_gets_same_token(scrubber):
    res = scrubber.scrub("Mail ana@example.com, then mail ana@example.com again.")
    assert res.sanitized_text == "Mail <EMAIL_1>, then mail <EMAIL_1> again."


def test_two_different_emails_get_numbered_tokens(scrubber):
    res = scrubber.scrub("Write to ana@example.com and ben@example.org.")
    assert res.sanitized_text == "Write to <EMAIL_1> and <EMAIL_2>."


def test_text_without_pii_is_unchanged(scrubber):
    text = "The weather is nice today, so let's walk to the park after lunch."
    res = scrubber.scrub(text)
    assert res.sanitized_text == text
    assert res.tokens_replaced_count == 0
    assert res.entity_types_found == []


def test_empty_string(scrubber):
    res = scrubber.scrub("")
    assert res.sanitized_text == ""
    assert res.tokens_replaced_count == 0


def test_very_long_string(scrubber):
    filler = "lorem ipsum dolor sit amet " * 400  # ~10.8k chars
    text = filler + "contact ana@example.com " + filler
    assert len(text) > 10_000
    res = scrubber.scrub(text)
    assert "ana@example.com" not in res.sanitized_text
    assert res.sanitized_text.count("<EMAIL_1>") == 1
    assert len(res.sanitized_text) < len(text)


@pytest.mark.parametrize("name", ["José Álvarez", "Zoë Müller", "Ångström Øberg"])
def test_unicode_names_after_title(scrubber, name):
    res = scrubber.scrub(f"Appointment with Dr. {name} tomorrow.")
    for part in name.split():
        assert part not in res.sanitized_text
    assert "<PERSON_1>" in res.sanitized_text


@pytest.mark.parametrize("phone", ["+91 9876543210", "+91 98765 43210", "+91-98765-43210", "09876543210"])
def test_indian_mobile_numbers(scrubber, phone):
    res = scrubber.scrub(f"Call me on {phone} after 6.")
    digits = phone.replace(" ", "").replace("-", "").replace("+91", "")
    assert phone not in res.sanitized_text
    assert digits[-5:] not in res.sanitized_text
    assert "PHONE" in res.entity_types_found


@pytest.mark.parametrize("aadhaar", ["1234 5678 9012", "1234-5678-9012", "123456789012"])
def test_aadhaar_style_numbers(scrubber, aadhaar):
    res = scrubber.scrub(f"My Aadhaar is {aadhaar}.")
    assert aadhaar not in res.sanitized_text
    assert "9012" not in res.sanitized_text
    assert "AADHAAR" in res.entity_types_found


def test_pan_number(scrubber):
    res = scrubber.scrub("PAN: ABCDE1234F for the tax filing.")
    assert "ABCDE1234F" not in res.sanitized_text
    assert "PAN" in res.entity_types_found
