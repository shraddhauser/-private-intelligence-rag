"""
Query Sensitivity and Computational Complexity Classifier for Tier Routing.
Decides whether a request is Tier 1 (On-Device SLM) or Tier 2 (Simulated PCC Enclave).
"""

import re
from typing import List, Dict, Any
from pydantic import BaseModel, Field


class ClassificationDecision(BaseModel):
    """Routing decision determining execution tier and privacy constraints."""
    tier: int = Field(description="1 for strictly On-Device SLM, 2 for Private Cloud Compute fallback")
    intent: str
    confidence: float
    rationale: str
    requires_pii_scrubbing: bool
    matched_signals: List[str] = Field(default_factory=list)


class QueryTierClassifier:
    """
    On-device classifier that evaluates:
      1. Privacy Sensitivity: Does the query touch personal data (calendar, notes, finances, health)?
      2. Computational Complexity: Does it require heavy multi-step reasoning, coding, or encyclopedic world knowledge?
    """

    PERSONAL_SIGNALS = [
        r"\b(?:my|i|me|we)\b",
        r"\b(?:calendar|appointment|doctor|flight|gate|hotel|ticket)\b",
        r"\b(?:rent|landlord|wifi|password|code|deposit|bank|balance|tax)\b",
        r"\b(?:notes?|memo|notification|messages?|remind|schedule)\b",
        r"\b(?:dr\.|sarah|marcus|elena|david|chang)\b"
    ]

    HEAVY_KNOWLEDGE_SIGNALS = [
        r"\b(?:explain|write\s+a\s+program|implement|algorithm|architecture\s+of)\b",
        r"\b(?:quantum|astronomy|calculus|proof|history\s+of|synthesize\s+a\s+comparative)\b",
        r"\b(?:code\s+in|python\s+script|rust|c\+\+|compiler|distributed\s+consensus)\b",
        r"\b(?:deep\s+reasoning|complex\s+analysis|philosophical)\b"
    ]

    def __init__(self):
        self._compiled_personal = [re.compile(p, re.IGNORECASE) for p in self.PERSONAL_SIGNALS]
        self._compiled_heavy = [re.compile(p, re.IGNORECASE) for p in self.HEAVY_KNOWLEDGE_SIGNALS]

    def classify(self, query: str) -> ClassificationDecision:
        query_clean = query.strip()
        matched_personal = []
        matched_heavy = []

        for p in self._compiled_personal:
            if p.search(query_clean):
                matched_personal.append(p.pattern)

        for h in self._compiled_heavy:
            if h.search(query_clean):
                matched_heavy.append(h.pattern)

        personal_score = len(matched_personal)
        heavy_score = len(matched_heavy)

        # Rule 1: Clear personal context request -> Tier 1 (On-Device)
        if personal_score > 0 and heavy_score == 0:
            return ClassificationDecision(
                tier=1,
                intent="PERSONAL_CONTEXT_RETRIEVAL",
                confidence=0.95,
                rationale="Query queries personal schedule, health, or credentials. Processed 100% on-device.",
                requires_pii_scrubbing=False,
                matched_signals=matched_personal
            )

        # Rule 2: Heavy reasoning or world knowledge without personal data -> Tier 2 (PCC Fallback)
        if heavy_score > 0 and personal_score == 0:
            return ClassificationDecision(
                tier=2,
                intent="HEAVY_WORLD_KNOWLEDGE",
                confidence=0.92,
                rationale="Query requires multi-step world reasoning or coding. Routed to Private Cloud Compute.",
                requires_pii_scrubbing=True,
                matched_signals=matched_heavy
            )

        # Rule 3: Mixed query (personal data + complex task) -> Tier 2 with Mandatory Reversible PII Scrubbing
        if personal_score > 0 and heavy_score > 0:
            return ClassificationDecision(
                tier=2,
                intent="HYBRID_COMPLEX_PERSONAL",
                confidence=0.88,
                rationale="Hybrid query requires heavy reasoning over personal data. PII must be scrubbed before PCC routing.",
                requires_pii_scrubbing=True,
                matched_signals=matched_personal + matched_heavy
            )

        # Default fallback: Treat as Tier 1 (Privacy-first default)
        return ClassificationDecision(
            tier=1,
            intent="LOCAL_ASSISTANT_QUERY",
            confidence=0.75,
            rationale="Defaulting to On-Device SLM (Privacy-by-Default architecture).",
            requires_pii_scrubbing=False,
            matched_signals=[]
        )
