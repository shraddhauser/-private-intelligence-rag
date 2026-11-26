"""
Mock (simulated) SLM backend.

This backend does NOT run a language model. It builds a templated answer from
the retrieved context so the rest of the pipeline (routing, retrieval, privacy,
CLI) can run on any machine without model weights.

Every response starts with ``[SIMULATED]`` and every ``GenerationMetrics`` it
returns has ``simulated=True``. Its timings are the wall-clock cost of string
formatting, not model latency, and must never be reported as TTFT or
throughput.
"""

import os
import time
from typing import Iterator, Optional

import psutil

from src.backend.base import BaseModelBackend, GenerationMetrics, GenerationResult

SIMULATED_PREFIX = "[SIMULATED]"


class MockModelBackend(BaseModelBackend):
    """Deterministic, weight-free stand-in for a local SLM."""

    def __init__(self, model_id: str = "mock-slm", max_tokens: int = 512, temperature: float = 0.2):
        super().__init__(model_id=model_id, max_tokens=max_tokens, temperature=temperature)
        self._process = psutil.Process(os.getpid())

    def load(self) -> None:
        self._is_loaded = True

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> GenerationResult:
        if not self._is_loaded:
            self.load()

        start_time = time.perf_counter()
        text = self._synthesize_local_context(prompt, system_prompt)
        words = text.split(" ")
        end_time = time.perf_counter()

        metrics = GenerationMetrics(
            # Wall-clock cost of templating only. Not a model measurement.
            time_to_first_token_ms=round((end_time - start_time) * 1000, 4),
            tokens_per_second=0.0,
            total_tokens=len(words),
            total_latency_ms=round((end_time - start_time) * 1000, 4),
            memory_rss_mb=round(self.get_memory_usage_mb(), 2),
            metal_peak_memory_mb=None,
            simulated=True,
        )
        return GenerationResult(text=text, metrics=metrics, backend="mock (simulated)", model_id=self.model_id)

    def stream_generate(self, prompt: str, system_prompt: Optional[str] = None) -> Iterator[str]:
        if not self._is_loaded:
            self.load()
        words = self._synthesize_local_context(prompt, system_prompt).split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")

    def _synthesize_local_context(self, prompt: str, system_prompt: Optional[str]) -> str:
        """Echo the retrieved context back as a templated answer."""
        if "Retrieved Personal Context:" in prompt:
            context_part = prompt.split("Retrieved Personal Context:")[1]
            if "User Query:" in context_part:
                context_body, _query_body = context_part.split("User Query:", 1)
            else:
                context_body = context_part
            return (
                f"{SIMULATED_PREFIX} Mock backend (no language model loaded). "
                f"Top retrieved local records:\n{context_body.strip()}"
            )

        return (
            f"{SIMULATED_PREFIX} Mock backend (no language model loaded). "
            f"No retrieved context was provided for this prompt."
        )

    def get_memory_usage_mb(self) -> float:
        return self._process.memory_info().rss / (1024 * 1024)
