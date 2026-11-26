"""
llama.cpp backend for quantized GGUF models (macOS, Windows, Linux).

Requires ``pip install llama-cpp-python`` and a local ``.gguf`` file, passed as
``gguf_path`` or via the ``GGUF_MODEL_PATH`` environment variable.

This backend only ever runs a real model. If no model can be loaded it raises
an error; the weight-free fallback lives in ``src/backend/mock_backend.py``
(``MockModelBackend``) and is clearly labeled as simulated.
"""

import os
import time
from typing import Iterator, List, Optional

import psutil

from src.backend.base import BaseModelBackend, GenerationMetrics, GenerationResult

try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    LLAMA_CPP_AVAILABLE = False
    Llama = None

DEFAULT_SYSTEM_PROMPT = "You are an on-device private personal assistant."


class LlamaModelBackend(BaseModelBackend):
    """Runs a quantized GGUF model through llama-cpp-python."""

    def __init__(
        self,
        model_id: str = "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        gguf_path: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        n_ctx: int = 2048,
        n_threads: Optional[int] = None,
        n_gpu_layers: int = -1,
    ):
        super().__init__(model_id=model_id, max_tokens=max_tokens, temperature=temperature)
        self.gguf_path = gguf_path or os.environ.get("GGUF_MODEL_PATH")
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self.n_gpu_layers = n_gpu_layers
        self.llm = None
        self._process = psutil.Process(os.getpid())

    @staticmethod
    def can_load(gguf_path: Optional[str]) -> bool:
        """True when llama-cpp-python is installed and the model file exists."""
        return bool(LLAMA_CPP_AVAILABLE and gguf_path and os.path.exists(gguf_path))

    def load(self) -> None:
        if not LLAMA_CPP_AVAILABLE:
            raise RuntimeError(
                "llama-cpp-python is not installed. Run `pip install llama-cpp-python`, "
                "or use the mock backend (`--backend mock`)."
            )
        if not self.gguf_path or not os.path.exists(self.gguf_path):
            raise RuntimeError(
                f"GGUF model not found at {self.gguf_path!r}. Pass --model PATH or set GGUF_MODEL_PATH."
            )
        self.llm = Llama(
            model_path=self.gguf_path,
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            n_gpu_layers=self.n_gpu_layers,  # -1 offloads all layers to Metal/Vulkan/CUDA if present
            verbose=False,
        )
        self._is_loaded = True

    def _messages(self, prompt: str, system_prompt: Optional[str]) -> List[dict]:
        return [
            {"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

    def stream_generate(self, prompt: str, system_prompt: Optional[str] = None) -> Iterator[str]:
        if not self._is_loaded:
            self.load()
        stream = self.llm.create_chat_completion(
            messages=self._messages(prompt, system_prompt),
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "")
            if delta:
                yield delta

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> GenerationResult:
        if not self._is_loaded:
            self.load()

        start_time = time.perf_counter()
        first_token_time = None
        chunks = []
        for delta in self.stream_generate(prompt, system_prompt):
            if first_token_time is None:
                first_token_time = time.perf_counter()
            chunks.append(delta)
        end_time = time.perf_counter()

        # Each streamed chunk from llama.cpp is one sampled token.
        token_count = len(chunks)
        ttft_ms = ((first_token_time or end_time) - start_time) * 1000
        decode_s = end_time - (first_token_time or end_time)
        decode_tps = (token_count - 1) / decode_s if token_count > 1 and decode_s > 0 else 0.0

        metrics = GenerationMetrics(
            time_to_first_token_ms=round(ttft_ms, 2),
            tokens_per_second=round(decode_tps, 2),
            total_tokens=token_count,
            total_latency_ms=round((end_time - start_time) * 1000, 2),
            memory_rss_mb=round(self.get_memory_usage_mb(), 2),
            metal_peak_memory_mb=None,
            simulated=False,
        )
        return GenerationResult(
            text="".join(chunks).strip(),
            metrics=metrics,
            backend="llama.cpp (GGUF)",
            model_id=self.model_id,
        )

    def get_memory_usage_mb(self) -> float:
        return self._process.memory_info().rss / (1024 * 1024)
