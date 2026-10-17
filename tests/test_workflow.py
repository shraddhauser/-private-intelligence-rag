"""
End-to-End Orchestration Workflow Tests.
"""

from src.ingestion.personal_data import PersonalContextLoader
from src.ingestion.vector_store import LocalHybridVectorStore
from src.backend.factory import get_backend
from src.pcc.server import SimulatedPCCService
from src.orchestrator.workflow import PrivateIntelligenceWorkflow


def test_tier_1_end_to_end_workflow():
    loader = PersonalContextLoader()
    docs = loader.load_all()
    store = LocalHybridVectorStore()
    store.add_documents(docs)
    workflow = PrivateIntelligenceWorkflow(vector_store=store)

    state = workflow.run("What is the gate access code from my notifications?")
    assert state.execution_tier == 1
    assert len(state.final_answer) > 0
    assert state.generation_metrics is not None
    assert state.generation_metrics.total_tokens > 0
    assert len(state.step_traces) >= 3


def test_tier_2_end_to_end_workflow_with_restoration():
    loader = PersonalContextLoader()
    docs = loader.load_all()
    store = LocalHybridVectorStore()
    store.add_documents(docs)
    workflow = PrivateIntelligenceWorkflow(vector_store=store)

    # Complex reasoning query referencing a personal contact
    query = "Write a Python script implementing the protocol discussed with Dr. Sarah Jenkins."
    state = workflow.run(query)

    assert state.execution_tier == 2
    assert state.attestation_verified is True
    assert len(state.final_answer) > 0
    # Ensure real identity is present in final answer, not left as raw <PERSON_1> token
    assert "<PERSON_" not in state.final_answer
