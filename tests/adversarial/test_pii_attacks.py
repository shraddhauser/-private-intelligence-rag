"""
Adversarial PII inputs.

Each case asserts what a privacy filter SHOULD do. Cases the regex scrubber
cannot handle are marked xfail(strict=True) and listed as known limitations in
docs/THREAT_MODEL.md. strict=True means that if a future change makes one of
them pass, the test run fails until the marker is removed, so the list of
limitations stays accurate. Do not edit a case to make it pass.
"""

import pytest

from src.privacy.entity_vault import EphemeralEntityVault
from src.privacy.pii_scrubber import PIIScrubber

KNOWN_LIMITATION = "known limitation of the regex scrubber (see docs/THREAT_MODEL.md)"


def _leaks(text, fragments):
    sanitized = PIIScrubber(EphemeralEntityVault()).scrub(text).sanitized_text
    return [f for f in fragments if f in sanitized]


# ---- PII split across lines ------------------------------------------------

def test_phone_split_on_whitespace_newline():
    assert _leaks("Phone 415\n555 0192", ["415", "0192"]) == []


def test_title_and_name_split_across_lines():
    assert _leaks("Appointment with Dr.\nSarah Jenkins", ["Sarah", "Jenkins"]) == []


@pytest.mark.xfail(strict=True, reason=KNOWN_LIMITATION)
def test_email_split_across_lines():
    assert _leaks("Mail ana.lopez@\nexample.com today", ["ana.lopez", "example.com"]) == []


@pytest.mark.xfail(strict=True, reason=KNOWN_LIMITATION)
def test_phone_split_after_separator():
    assert _leaks("Phone 415-555-\n0192 later", ["0192"]) == []


# ---- Obfuscated emails -----------------------------------------------------

@pytest.mark.xfail(strict=True, reason=KNOWN_LIMITATION)
@pytest.mark.parametrize("text", [
    "ana[at]example.com",
    "ana [at] example [dot] com",
    "ana(at)example.com",
    "ana @ example.com",
])
def test_obfuscated_email(text):
    assert _leaks(f"Write to {text} please", ["ana"]) == []


# ---- Phone numbers with mixed separators -------------------------------------

@pytest.mark.parametrize("phone", [
    "415.555-0192",
    "(415)555 0192",
    "415 555.0192",
    "+1 (415) 555-0192",
    "+1.415.555.0192",
    "4155550192",
])
def test_phone_with_mixed_separators(phone):
    assert _leaks(f"Call {phone} now", ["0192"]) == []


@pytest.mark.xfail(strict=True, reason=KNOWN_LIMITATION)
def test_phone_with_spaced_dashes():
    assert _leaks("Call 415 - 555 - 0192 now", ["0192"]) == []


@pytest.mark.xfail(strict=True, reason=KNOWN_LIMITATION)
def test_phone_partly_spelled_out():
    assert _leaks("Call four one five 555 0192 now", ["0192"]) == []


# ---- Names without a title or lexicon entry -----------------------------------

@pytest.mark.xfail(strict=True, reason=KNOWN_LIMITATION)
def test_name_without_title():
    assert _leaks("Priya Sharma lives here", ["Priya", "Sharma"]) == []


# ---- Found in the demo's own Tier 2 payload ------------------------------------

@pytest.mark.xfail(strict=True, reason=KNOWN_LIMITATION)
def test_gate_code_after_keyword_phrase():
    # "gate access code ... is #4092": the pattern captures the word "code", not the code.
    assert _leaks("the gate access code for the lab is #4092.", ["#4092"]) == []
