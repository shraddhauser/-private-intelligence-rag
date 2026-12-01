"""The simulated PCC service must refuse payloads that still contain raw PII."""

import pytest

from src.pcc.attestation import EnclaveAttestationAuthority
from src.pcc.server import PCCInferenceRequest, SimulatedPCCService


def _request(prompt):
    return PCCInferenceRequest(sanitized_prompt=prompt, client_nonce=EnclaveAttestationAuthority.generate_device_nonce())


@pytest.mark.parametrize("prompt", [
    "Summarise the thread with ana@example.com please.",
    "Call the landlord on 650-555-8821 about the lease.",
    "Their SSN is 123-45-6789.",
])
def test_rejects_raw_pii(prompt):
    with pytest.raises(ValueError, match="Raw unmasked PII"):
        SimulatedPCCService().process_request(_request(prompt))


def test_accepts_fully_tokenised_payload(scrubber):
    raw = "Email ana@example.com or call 650-555-8821 about <the> lease."
    sanitized = scrubber.scrub(raw).sanitized_text
    resp = SimulatedPCCService().process_request(_request(sanitized))
    assert resp.response_text
    assert resp.attestation.nonce


def test_http_endpoint_returns_400_for_raw_pii():
    from fastapi.testclient import TestClient

    from src.pcc.server import app

    client = TestClient(app)
    r = client.post("/v1/enclave/chat", json={"sanitized_prompt": "mail ana@example.com", "client_nonce": "abc"})
    assert r.status_code == 400
    ok = client.post("/v1/enclave/chat", json={"sanitized_prompt": "mail <EMAIL_1>", "client_nonce": "abc"})
    assert ok.status_code == 200
    assert "attestation" in ok.json()
