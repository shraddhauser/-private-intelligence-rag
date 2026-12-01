"""Simulated attestation: nonce, signature and image-hash checks."""

from src.pcc.attestation import EnclaveAttestationAuthority as EAA


def _fresh_report(image_hash=EAA.KNOWN_GOLDEN_HASH):
    nonce = EAA.generate_device_nonce()
    return nonce, EAA.sign_attestation(nonce=nonce, image_hash=image_hash)


def test_valid_nonce_and_signature_pass():
    nonce, report = _fresh_report()
    ok, msg = EAA.verify_attestation(report, expected_nonce=nonce)
    assert ok, msg


def test_old_report_replayed_for_new_challenge_fails():
    _, old_report = _fresh_report()
    new_nonce = EAA.generate_device_nonce()
    ok, msg = EAA.verify_attestation(old_report, expected_nonce=new_nonce)
    assert not ok
    assert "Nonce mismatch" in msg


def test_same_nonce_used_twice_fails():
    nonce, report = _fresh_report()
    assert EAA.verify_attestation(report, expected_nonce=nonce)[0]
    ok, msg = EAA.verify_attestation(report, expected_nonce=nonce)
    assert not ok
    assert "already used" in msg


def test_tampered_signature_fails():
    nonce, report = _fresh_report()
    flipped = ("0" if report.attestation_signature[0] != "0" else "1") + report.attestation_signature[1:]
    tampered = report.model_copy(update={"attestation_signature": flipped})
    ok, msg = EAA.verify_attestation(tampered, expected_nonce=nonce)
    assert not ok
    assert "signature" in msg.lower()


def test_wrong_image_hash_fails_even_if_signed():
    nonce, report = _fresh_report(image_hash="f" * 64)
    ok, msg = EAA.verify_attestation(report, expected_nonce=nonce)
    assert not ok
    assert "image hash" in msg


def test_expired_report_fails():
    nonce, report = _fresh_report()
    old = report.model_copy(update={"timestamp": report.timestamp - EAA.ATTESTATION_TTL_S - 1})
    ok, msg = EAA.verify_attestation(old, expected_nonce=nonce)
    assert not ok
    assert "expired" in msg.lower()
