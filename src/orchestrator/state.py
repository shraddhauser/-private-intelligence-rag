"""
State Definition for the Private Intelligence RAG Workflow.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from src.ingestion.vector_store import SearchResult
from src.router.classifier import ClassificationDecision
from src.privacy.differential_privacy import DPNoiseReport
from src.backend.base import GenerationMetrics


class WorkflowStepTrace(BaseModel):
    """Log record of an individual workflow node execution."""
    step_name: str
    timestamp: float
    duration_ms: float
    details: Dict[str, Any] = Field(default_factory=dict)


class WorkflowState(BaseModel):
    """Execution state passed through the orchestration graph."""
    raw_query: str
    classification: Optional[ClassificationDecision] = None
    execution_tier: int = 1
    
    # Retrieval
    retrieved_documents: List[SearchResult] = Field(default_factory=list)
    retrieval_context_text: str = ""
    
    # Privacy & Redaction
    sanitized_prompt: str = ""
    entity_vault_manifest: Dict[str, str] = Field(default_factory=dict)
    differential_privacy_reports: List[DPNoiseReport] = Field(default_factory=list)
    
    # Enclave & Generation
    raw_response_text: str = ""
    final_answer: str = ""
    attestation_verified: bool = False
    
    # Hardware & Latency Profiling
    generation_metrics: Optional[GenerationMetrics] = None
    step_traces: List[WorkflowStepTrace] = Field(default_factory=list)
