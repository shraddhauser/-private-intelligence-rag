"""Tier 2 trace order and the payload that actually reaches the (simulated) PCC."""

import re

from src.orchestrator.workflow import PrivateIntelligenceWorkflow
from src.pcc.server import SimulatedPCCService

TIER2_QUERY = "Write a Python script implementing the protocol discussed with Dr. Sarah Jenkins."
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+\d{1,3}[-\s])?\(?\b\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")


class RecordingPCCService(SimulatedPCCService):
    def __init__(self):
        super().__init__()
        self.requests = []

    def process_request(self, request):
        self.requests.append(request)
        return super().process_request(request)


def _corpus_pii(docs):
    found = set()
    for d in docs:
        found.update(EMAIL_RE.findall(d.text))
        found.update(m.strip() for m in PHONE_RE.findall(d.text))
    return found


def test_tier2_trace_order(store):
    state = PrivateIntelligenceWorkflow(vector_store=store, pcc_service=RecordingPCCService()).run(TIER2_QUERY)
    assert state.execution_tier == 2
    assert [t.step_name for t in state.step_traces] == [
        "ClassifyQuery", "LocalHybridRetrieval", "SanitizePII", "CallPCCEnclave", "RestoreEntities",
    ]


def test_raw_pii_never_reaches_pcc(store, personal_docs):
    pcc = RecordingPCCService()
    state = PrivateIntelligenceWorkflow(vector_store=store, pcc_service=pcc).run(TIER2_QUERY)
    assert len(pcc.requests) == 1
    payload = pcc.requests[0].sanitized_prompt

    assert "Sarah Jenkins" not in payload
    pii = _corpus_pii(personal_docs)
    assert pii, "corpus should contain emails/phones for this test to mean anything"
    for value in pii:
        assert value not in payload, f"raw PII {value!r} reached the PCC payload"
    # ...but restoration brings identities back for the user.
    assert "<PERSON_" not in state.final_answer


def test_tier1_never_calls_pcc(store):
    pcc = RecordingPCCService()
    state = PrivateIntelligenceWorkflow(vector_store=store, pcc_service=pcc).run(
        "What is the gate access code from my notifications?"
    )
    assert state.execution_tier == 1
    assert pcc.requests == []
