"""
Tests for query tier classification and routing logic.
"""

from src.router.classifier import QueryTierClassifier


def test_tier_1_personal_routing():
    classifier = QueryTierClassifier()
    decision = classifier.classify("When is my oncology appointment with Dr. Sarah?")
    assert decision.tier == 1
    assert decision.intent == "PERSONAL_CONTEXT_RETRIEVAL"
    assert decision.confidence >= 0.9


def test_tier_2_world_knowledge_routing():
    classifier = QueryTierClassifier()
    decision = classifier.classify("Implement a distributed consensus algorithm with Byzantine fault tolerance.")
    assert decision.tier == 2
    assert decision.intent == "HEAVY_WORLD_KNOWLEDGE"
    assert decision.requires_pii_scrubbing is True


def test_tier_2_hybrid_routing():
    classifier = QueryTierClassifier()
    decision = classifier.classify("Explain the complex mathematical proof for my tax calculation algorithm.")
    assert decision.tier == 2
    assert decision.requires_pii_scrubbing is True
