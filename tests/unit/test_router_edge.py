"""Router edge cases: every input must produce a valid decision."""

import pytest

from src.router.classifier import ClassificationDecision, QueryTierClassifier


def _valid(d):
    assert isinstance(d, ClassificationDecision)
    assert d.tier in (1, 2)
    assert 0.0 <= d.confidence <= 1.0
    assert d.intent
    assert d.rationale


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_empty_query_defaults_to_local(query):
    d = QueryTierClassifier().classify(query)
    _valid(d)
    assert d.tier == 1


def test_mixed_personal_and_world_knowledge_goes_to_tier2_with_scrubbing():
    d = QueryTierClassifier().classify("Explain the algorithm behind my calendar reminders")
    _valid(d)
    assert d.tier == 2
    assert d.intent == "HYBRID_COMPLEX_PERSONAL"
    assert d.requires_pii_scrubbing


def test_very_long_query():
    d = QueryTierClassifier().classify("what is on my calendar " * 2000)
    _valid(d)
    assert d.tier == 1


@pytest.mark.parametrize("query", ["¿Cuándo es mi cita con el médico?", "मेरी अपॉइंटमेंट कब है?", "明天的会议在哪里？"])
def test_non_english_returns_valid_decision(query):
    _valid(QueryTierClassifier().classify(query))
