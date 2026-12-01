"""
Tests for on-device model backends.
"""

from src.backend.base import BaseModelBackend, GenerationResult
from src.backend.factory import get_backend
from src.backend.mock_backend import MockModelBackend


def test_backend_initialization():
    backend = get_backend()
    assert isinstance(backend, BaseModelBackend)
    assert backend.model_id is not None


def test_generation_and_metrics():
    # The weight-free fallback that used to live inside LlamaModelBackend is now MockModelBackend.
    backend = MockModelBackend()
    res = backend.generate(prompt="What is on my calendar?", system_prompt="You are a personal assistant.")
    assert isinstance(res, GenerationResult)
    assert len(res.text) > 0
    assert res.metrics.time_to_first_token_ms > 0
    assert res.metrics.total_tokens > 0
    assert res.metrics.memory_rss_mb > 0
    assert res.metrics.simulated is True
    assert res.text.startswith("[SIMULATED]")
