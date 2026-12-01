"""
Simulates Apple Private Cloud Compute concepts; no real enclave or network call.

Simulated Private Cloud Compute (PCC) Service.
Enforces stateless execution, zero data retention, and strict input PII rejection.
"""

import re
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.pcc.attestation import AttestationReport, EnclaveAttestationAuthority

RAW_PII_LEAK_CHECK = [
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    re.compile(r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
]


def assert_no_raw_pii(prompt: str) -> None:
    """Leak guard shared by every cloud service: refuse payloads with raw email/phone/SSN."""
    for pattern in RAW_PII_LEAK_CHECK:
        if pattern.search(prompt):
            raise ValueError("SECURITY VIOLATION: Raw unmasked PII detected in cloud payload! Request aborted.")


class PCCInferenceRequest(BaseModel):
    """Payload sent from on-device client to Private Cloud Compute."""
    sanitized_prompt: str
    client_nonce: str
    max_tokens: int = 1024
    temperature: float = 0.3


class PCCInferenceResponse(BaseModel):
    """Response returned by a cloud service (simulated PCC or a real API)."""
    response_text: str
    attestation: Optional[AttestationReport] = None  # None for real cloud APIs: no enclave to attest
    model_name: str = "simulated-pcc"
    enclave_latency_ms: float
    retention_verified: bool = False
    simulated: bool = True


class SimulatedPCCService:
    """
    Simulated cloud service modelled on Apple Private Cloud Compute.

    No model runs here: responses are templated strings that start with
    [SIMULATED]. It demonstrates the boundary checks (PII leak guard, simulated
    attestation flow with nonce + signature) and never stores requests.
    """

    simulated = True
    RAW_PII_LEAK_CHECK = RAW_PII_LEAK_CHECK

    def __init__(self):
        self.image_hash = EnclaveAttestationAuthority.KNOWN_GOLDEN_HASH

    def process_request(self, request: PCCInferenceRequest) -> PCCInferenceResponse:
        """
        Execute stateless enclave inference.
        Throws security exception if raw PII leaked across the network boundary.
        """
        # Guard 1: Verify prompt does not leak raw unmasked PII
        assert_no_raw_pii(request.sanitized_prompt)

        start_time = time.perf_counter()

        # Simulated attestation for this transaction
        attestation = EnclaveAttestationAuthority.sign_attestation(
            nonce=request.client_nonce,
            image_hash=self.image_hash
        )

        # Templated stand-in for a cloud model operating over pseudonymized tokens
        reasoning_response = self._synthesize_cloud_response(request.sanitized_prompt)

        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000

        # Nothing from the request is stored.
        return PCCInferenceResponse(
            response_text=reasoning_response,
            attestation=attestation,
            model_name="simulated-pcc",
            enclave_latency_ms=round(latency_ms, 2),
            retention_verified=True,
            simulated=True,
        )

    def _synthesize_cloud_response(self, prompt: str) -> str:
        """Templated stand-in for a large cloud model (no model is called)."""
        if "algorithm" in prompt.lower() or "implement" in prompt.lower() or "code" in prompt.lower():
            return (
                "[SIMULATED] Templated cloud answer (no model was called).\n"
                "```python\n"
                "def solve_distributed_consensus(nodes, quorum_threshold):\n"
                "    active_quorum = [n for n in nodes if n.is_alive()]\n"
                "    return len(active_quorum) >= quorum_threshold\n"
                "```\n\n"
                "The cloud side only saw the scrubbed prompt with placeholder tokens."
            )

        if "<PERSON_" in prompt or "<LOCATION_" in prompt or "<FINANCIAL_" in prompt:
            return (
                f"[SIMULATED] Templated cloud answer for: {prompt[:80]}...\n"
                f"The interaction involving <PERSON_1> at <LOCATION_1> was reviewed. "
                f"Recommendations: sign preliminary documents before arrival and budget for contingencies. "
                f"(Identities stayed as placeholder tokens on the cloud side.)"
            )

        return (
            f"[SIMULATED] Templated cloud answer (no model was called) for: '{prompt.strip()[:100]}'"
        )


# FastAPI app exposing the simulated service over HTTP (run: uvicorn src.pcc.server:app --port 8765)
app = FastAPI(title="Simulated PCC service (modelled on Apple Private Cloud Compute)", version="1.0.0")
_service = SimulatedPCCService()


@app.post("/v1/enclave/chat", response_model=PCCInferenceResponse)
async def chat_enclave(request: PCCInferenceRequest):
    try:
        return _service.process_request(request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
