"""
Optional REAL cloud backend for Tier 2 (OpenAI-compatible chat completions API).

Unlike SimulatedPCCService this makes a real network call, so there is no
enclave and no attestation: ``attestation`` is None and the workflow reports
``attestation_verified = False``. The same leak guard runs before anything is
sent, and only the scrubbed prompt (with <TOKEN> placeholders) leaves the
process.

Configure with environment variables (see .env.example):
    CLOUD_BACKEND=openai
    CLOUD_API_KEY=...                 # never commit this
    CLOUD_BASE_URL=https://api.openai.com/v1                              (OpenAI, default)
                   https://generativelanguage.googleapis.com/v1beta/openai (Gemini)
    CLOUD_MODEL=gpt-4o-mini           (or e.g. gemini-2.0-flash)

Tests always mock the HTTP transport.
"""

import os
import time
from typing import Optional

import httpx

from src.pcc.server import PCCInferenceRequest, PCCInferenceResponse, SimulatedPCCService, assert_no_raw_pii

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
SYSTEM_PROMPT = (
    "Personal details in the user's message have been replaced by placeholder tokens such as <PERSON_1> "
    "or <EMAIL_2>. Never guess what they stand for. When you refer to one, copy the token exactly."
)


class OpenAICompatibleCloudService:
    """Tier 2 cloud call to an OpenAI-compatible endpoint (OpenAI, Gemini, a local server, ...)."""

    simulated = False

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: float = 60.0,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.api_key = api_key or os.environ.get("CLOUD_API_KEY")
        if not self.api_key:
            raise RuntimeError("CLOUD_API_KEY is not set (see .env.example).")
        self.base_url = (base_url or os.environ.get("CLOUD_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.environ.get("CLOUD_MODEL") or DEFAULT_MODEL
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout_s, transport=transport)

    def process_request(self, request: PCCInferenceRequest) -> PCCInferenceResponse:
        assert_no_raw_pii(request.sanitized_prompt)  # before any byte leaves the process

        t0 = time.perf_counter()
        r = self._client.post(
            "/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": request.sanitized_prompt},
                ],
                "max_tokens": request.max_tokens,
                "temperature": request.temperature,
            },
        )
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
        latency_ms = (time.perf_counter() - t0) * 1000

        return PCCInferenceResponse(
            response_text=text,
            attestation=None,
            model_name=self.model,
            enclave_latency_ms=round(latency_ms, 2),
            retention_verified=False,  # we cannot verify a third-party API's retention policy
            simulated=False,
        )


def get_cloud_service(name: Optional[str] = None):
    """'simulated' (default) or 'openai', from the argument or CLOUD_BACKEND."""
    choice = (name or os.environ.get("CLOUD_BACKEND") or "simulated").lower().strip()
    if choice == "simulated":
        return SimulatedPCCService()
    if choice == "openai":
        return OpenAICompatibleCloudService()
    raise ValueError(f"Unknown cloud backend {choice!r}; expected 'simulated' or 'openai'")
