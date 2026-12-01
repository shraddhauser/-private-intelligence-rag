"""Backend factory selection and the real llama.cpp code path (with a fake Llama)."""

import pytest

from src.backend import factory, llama_backend
from src.backend.llama_backend import LlamaModelBackend
from src.backend.mock_backend import MockModelBackend


def test_explicit_mock():
    assert isinstance(factory.get_backend(backend="mock"), MockModelBackend)


def test_unknown_backend_rejected():
    with pytest.raises(ValueError):
        factory.get_backend(backend="gpt-9000")


def test_auto_without_model_falls_back_to_mock(monkeypatch, caplog):
    monkeypatch.delenv("BACKEND_TYPE", raising=False)
    monkeypatch.setattr(factory, "MLX_AVAILABLE", False)
    with caplog.at_level("WARNING"):
        b = factory.get_backend()
    assert isinstance(b, MockModelBackend)
    assert "SIMULATED" in caplog.text


def test_mlx_requested_but_missing_raises(monkeypatch):
    monkeypatch.setattr(factory, "MLX_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="mlx"):
        factory.get_backend(backend="mlx")


def test_llama_without_model_raises_on_load(tmp_path):
    b = factory.get_backend(backend="llama", model_path=str(tmp_path / "missing.gguf"))
    assert isinstance(b, LlamaModelBackend)
    with pytest.raises(RuntimeError):
        b.load()


class _FakeLlama:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def create_chat_completion(self, messages, max_tokens, temperature, stream):
        for tok in ["Your", " appointment", " is", " at", " 10."]:
            yield {"choices": [{"delta": {"content": tok}}]}


def test_auto_picks_llama_when_model_exists(monkeypatch, tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    monkeypatch.delenv("BACKEND_TYPE", raising=False)
    monkeypatch.setattr(factory, "MLX_AVAILABLE", False)
    monkeypatch.setattr(llama_backend, "LLAMA_CPP_AVAILABLE", True)
    monkeypatch.setattr(llama_backend, "Llama", _FakeLlama)

    b = factory.get_backend(model_path=str(model))
    assert isinstance(b, LlamaModelBackend)
    res = b.generate("When is my appointment?")
    assert res.text == "Your appointment is at 10."
    assert res.metrics.simulated is False
    assert res.metrics.total_tokens == 5
    assert res.metrics.time_to_first_token_ms >= 0
