"""
Orchestration State Machine for Private Intelligence RAG Engine.
Coordinates on-device classification, local hybrid retrieval, edge SLM execution,
differential privacy noise injection, and reversible PCC cloud delegation.
"""

import time
from typing import Optional

from src.backend.base import BaseModelBackend, GenerationMetrics
from src.backend.factory import get_backend
from src.ingestion.vector_store import LocalHybridVectorStore
from src.orchestrator.state import WorkflowState, WorkflowStepTrace
from src.pcc.attestation import EnclaveAttestationAuthority
from src.pcc.server import PCCInferenceRequest, SimulatedPCCService
from src.privacy.differential_privacy import DifferentialPrivacyEngine, PrivacyBudgetExceeded
from src.privacy.entity_vault import EphemeralEntityVault
from src.privacy.pii_scrubber import PIIScrubber
from src.router.classifier import QueryTierClassifier


class PrivateIntelligenceWorkflow:
    """
    Main state machine orchestrating the privacy-preserving RAG lifecycle.
    """

    def __init__(
        self,
        vector_store: LocalHybridVectorStore,
        backend: Optional[BaseModelBackend] = None,
        pcc_service: Optional[SimulatedPCCService] = None,
        dp_epsilon: float = 0.5
    ):
        self.vector_store = vector_store
        self.backend = backend or get_backend()
        self.pcc_service = pcc_service or SimulatedPCCService()
        self.classifier = QueryTierClassifier()
        self.dp_engine = DifferentialPrivacyEngine(initial_budget_epsilon=10.0)
        self.dp_epsilon = dp_epsilon

    def run(self, query: str) -> WorkflowState:
        """Execute the full RAG state machine for a user query."""
        state = WorkflowState(raw_query=query)

        # Node 1: Intent & Tier Classification
        self._step_classify(state)

        # Branching Router
        if state.execution_tier == 1:
            # Tier 1: Strictly On-Device Pipeline
            self._step_retrieve_local(state)
            self._step_execute_local_slm(state)
        else:
            # Tier 2: Private Cloud Compute Pipeline with Reversible Redaction
            self._step_retrieve_local(state)  # Check if context needed for synthesis
            self._step_sanitize_pii(state)
            self._step_call_pcc(state)
            self._step_restore_entities(state)

        return state

    def _step_classify(self, state: WorkflowState) -> None:
        t0 = time.perf_counter()
        decision = self.classifier.classify(state.raw_query)
        state.classification = decision
        state.execution_tier = decision.tier
        duration_ms = (time.perf_counter() - t0) * 1000

        state.step_traces.append(
            WorkflowStepTrace(
                step_name="ClassifyQuery",
                timestamp=t0,
                duration_ms=round(duration_ms, 2),
                details={"tier": decision.tier, "intent": decision.intent, "confidence": decision.confidence}
            )
        )

    def _step_retrieve_local(self, state: WorkflowState) -> None:
        t0 = time.perf_counter()
        results = self.vector_store.search(state.raw_query, top_k=2)
        state.retrieved_documents = results

        # Laplace noise on the retrieval scores, with epsilon budget accounting.
        # The noisy scores are reported in the trace only; ranking uses the raw scores.
        noisy_scores = []
        budget_exhausted = False
        for r in results:
            try:
                noisy_val, report = self.dp_engine.apply_laplace_noise(r.combined_score, epsilon=self.dp_epsilon)
            except PrivacyBudgetExceeded:
                budget_exhausted = True
                break
            state.differential_privacy_reports.append(report)
            noisy_scores.append(noisy_val)

        # Build context prompt
        context_snippets = [f"[{r.source_type.upper()}] {r.text}" for r in results]
        state.retrieval_context_text = "\n\n".join(context_snippets)
        duration_ms = (time.perf_counter() - t0) * 1000

        state.step_traces.append(
            WorkflowStepTrace(
                step_name="LocalHybridRetrieval",
                timestamp=t0,
                duration_ms=round(duration_ms, 2),
                details={
                    "docs_retrieved": len(results),
                    "dp_noise_injected": len(noisy_scores),
                    "dp_budget_exhausted": budget_exhausted,
                }
            )
        )

    def _step_execute_local_slm(self, state: WorkflowState) -> None:
        t0 = time.perf_counter()
        prompt = (
            f"Retrieved Personal Context:\n{state.retrieval_context_text}\n\n"
            f"User Query: {state.raw_query}"
        )
        system_prompt = (
            "You are a private on-device personal assistant. Answer the user's question using the retrieved "
            "context. Keep responses concise, direct, and private."
        )

        result = self.backend.generate(prompt=prompt, system_prompt=system_prompt)
        state.final_answer = result.text
        state.generation_metrics = result.metrics
        duration_ms = (time.perf_counter() - t0) * 1000

        state.step_traces.append(
            WorkflowStepTrace(
                step_name="ExecuteLocalSLM",
                timestamp=t0,
                duration_ms=round(duration_ms, 2),
                details={
                    "backend": result.backend,
                    "ttft_ms": result.metrics.time_to_first_token_ms,
                    "tps": result.metrics.tokens_per_second,
                    "ram_mb": result.metrics.memory_rss_mb
                }
            )
        )

    def _step_sanitize_pii(self, state: WorkflowState) -> None:
        t0 = time.perf_counter()
        vault = EphemeralEntityVault()
        scrubber = PIIScrubber(vault)

        combined_input = f"{state.raw_query}\nContext: {state.retrieval_context_text}"
        scrub_res = scrubber.scrub(combined_input)

        state.sanitized_prompt = scrub_res.sanitized_text
        state.entity_vault_manifest = vault.get_audit_manifest()
        duration_ms = (time.perf_counter() - t0) * 1000

        # Store vault on instance temporarily for restoration step
        self._current_vault = vault

        state.step_traces.append(
            WorkflowStepTrace(
                step_name="SanitizePII",
                timestamp=t0,
                duration_ms=round(duration_ms, 2),
                details={
                    "tokens_replaced": scrub_res.tokens_replaced_count,
                    "entities_found": scrub_res.entity_types_found
                }
            )
        )

    def _step_call_pcc(self, state: WorkflowState) -> None:
        t0 = time.perf_counter()
        device_nonce = EnclaveAttestationAuthority.generate_device_nonce()

        pcc_req = PCCInferenceRequest(
            sanitized_prompt=state.sanitized_prompt,
            client_nonce=device_nonce
        )

        pcc_resp = self.pcc_service.process_request(pcc_req)

        # Simulated attestation check. A real cloud API returns no attestation,
        # so there is nothing to verify and the state says so.
        if pcc_resp.attestation is not None:
            is_valid, msg = EnclaveAttestationAuthority.verify_attestation(
                pcc_resp.attestation,
                expected_nonce=device_nonce
            )
        else:
            is_valid, msg = False, "No attestation (real cloud API, not an enclave)"

        state.attestation_verified = is_valid
        state.raw_response_text = pcc_resp.response_text
        duration_ms = (time.perf_counter() - t0) * 1000

        # The simulated PCC returns templated text, so its latency is not a model
        # measurement. A real cloud call is not streamed, so TTFT and throughput
        # are not reported; total_latency_ms is the measured round trip.
        state.generation_metrics = GenerationMetrics(
            time_to_first_token_ms=0.0,
            tokens_per_second=0.0,
            total_tokens=len(pcc_resp.response_text.split()),
            total_latency_ms=round(duration_ms, 2),
            memory_rss_mb=round(self.backend.get_memory_usage_mb(), 2),
            metal_peak_memory_mb=None,
            simulated=pcc_resp.simulated,
        )

        state.step_traces.append(
            WorkflowStepTrace(
                step_name="CallPCCEnclave",
                timestamp=t0,
                duration_ms=round(duration_ms, 2),
                details={
                    "attestation_verified": is_valid,
                    "attestation_message": msg,
                    "cloud_model": pcc_resp.model_name,
                    "simulated": pcc_resp.simulated,
                    "latency_ms": pcc_resp.enclave_latency_ms,
                }
            )
        )

    def _step_restore_entities(self, state: WorkflowState) -> None:
        t0 = time.perf_counter()
        if hasattr(self, "_current_vault") and self._current_vault:
            # Restore identities inside local memory boundary
            state.final_answer = self._current_vault.restore_entities(state.raw_response_text)
            self._current_vault.clear()
            self._current_vault = None
        else:
            state.final_answer = state.raw_response_text

        duration_ms = (time.perf_counter() - t0) * 1000
        state.step_traces.append(
            WorkflowStepTrace(
                step_name="RestoreEntities",
                timestamp=t0,
                duration_ms=round(duration_ms, 2),
                details={"final_answer_length": len(state.final_answer)}
            )
        )
