"""Optional real cloud backend, with the HTTP transport mocked (no network)."""

import json

import httpx
import pytest

from src.orchestrator.workflow import PrivateIntelligenceWorkflow
from src.pcc.cloud_client import OpenAICompatibleCloudService, get_cloud_service
from src.pcc.server import PCCInferenceRequest, SimulatedPCCService


def _service(handler):
    return OpenAICompatibleCloudService(
        api_key="test-key", base_url="https://cloud.test/v1", model="test-model",
        transport=httpx.MockTransport(handler),
    )


def _ok(text):
    def handler(request):
        handler.calls.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})
    handler.calls = []
    return handler


def test_sends_only_sanitized_prompt_and_parses_reply():
    handler = _ok("Sure, <PERSON_1> can be reached at <EMAIL_1>.")
    resp = _service(handler).process_request(PCCInferenceRequest(sanitized_prompt="Email <EMAIL_1>", client_nonce="n"))

    assert resp.response_text == "Sure, <PERSON_1> can be reached at <EMAIL_1>."
    assert resp.simulated is False and resp.attestation is None
    (req,) = handler.calls
    assert req.url == "https://cloud.test/v1/chat/completions"
    assert req.headers["Authorization"] == "Bearer test-key"
    body = json.loads(req.content)
    assert body["model"] == "test-model"
    assert body["messages"][-1]["content"] == "Email <EMAIL_1>"


def test_raw_pii_is_blocked_before_any_network_call():
    handler = _ok("unused")
    with pytest.raises(ValueError, match="Raw unmasked PII"):
        _service(handler).process_request(PCCInferenceRequest(sanitized_prompt="mail ana@example.com", client_nonce="n"))
    assert handler.calls == []


def test_http_error_propagates():
    svc = _service(lambda r: httpx.Response(401, json={"error": "bad key"}))
    with pytest.raises(httpx.HTTPStatusError):
        svc.process_request(PCCInferenceRequest(sanitized_prompt="hello", client_nonce="n"))


def test_missing_key_is_a_clear_error():
    with pytest.raises(RuntimeError, match="CLOUD_API_KEY"):
        OpenAICompatibleCloudService()


def test_factory_defaults_to_simulated():
    assert isinstance(get_cloud_service(), SimulatedPCCService)
    with pytest.raises(ValueError):
        get_cloud_service("carrier-pigeon")


def test_workflow_with_real_cloud_restores_tokens_and_reports_no_attestation(store):
    handler = _ok("Here is a plan for <PERSON_1>.")
    wf = PrivateIntelligenceWorkflow(vector_store=store, pcc_service=_service(handler))
    state = wf.run("Write a Python script implementing the protocol discussed with Dr. Sarah Jenkins.")

    assert state.execution_tier == 2
    assert state.attestation_verified is False
    assert state.generation_metrics.simulated is False
    assert "Sarah Jenkins" in state.final_answer
    sent = json.loads(handler.calls[0].content)["messages"][-1]["content"]
    assert "Sarah Jenkins" not in sent
