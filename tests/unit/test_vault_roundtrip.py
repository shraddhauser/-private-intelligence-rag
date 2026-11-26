"""Property test: restoring a scrubbed text gives back the original text."""

from hypothesis import given, settings
from hypothesis import strategies as st

from src.privacy.entity_vault import EphemeralEntityVault
from src.privacy.pii_scrubber import PIIScrubber

# Plain words that none of the scrubber patterns react to.
WORDS = ["hello", "please", "send", "the", "report", "to", "or", "and", "tomorrow", "thanks", "reach", "me", "via"]

_lower = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=8)
emails = st.builds(
    lambda user, dom, tld: f"{user}@{dom}.{tld}",
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=10),
    _lower,
    st.sampled_from(["com", "org", "net", "io"]),
)
_d = st.integers(min_value=0, max_value=9).map(str)
phones = st.builds(
    lambda a, b, c, fmt: fmt.format(a=a, b=b, c=c),
    st.text(alphabet="23456789", min_size=3, max_size=3),
    st.text(alphabet="0123456789", min_size=3, max_size=3),
    st.text(alphabet="0123456789", min_size=4, max_size=4),
    st.sampled_from(["{a}-{b}-{c}", "({a}) {b}-{c}", "+1 {a} {b} {c}", "{a}.{b}.{c}"]),
)
pieces = st.lists(st.one_of(st.sampled_from(WORDS), emails, phones), min_size=1, max_size=12)


@settings(max_examples=300, deadline=None)
@given(pieces)
def test_restore_of_scrub_is_identity(parts):
    text = " ".join(parts)
    vault = EphemeralEntityVault()
    sanitized = PIIScrubber(vault).scrub(text).sanitized_text
    assert vault.restore_entities(sanitized) == text


@settings(max_examples=200, deadline=None)
@given(st.lists(st.one_of(emails, phones), min_size=1, max_size=6))
def test_no_raw_email_or_phone_survives(parts):
    text = " and ".join(parts)
    sanitized = PIIScrubber(EphemeralEntityVault()).scrub(text).sanitized_text
    for p in parts:
        assert p not in sanitized
