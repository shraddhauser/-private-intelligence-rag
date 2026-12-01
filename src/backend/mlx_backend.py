"""
Apple MLX Backend for On-Device SLM Inference on Apple Silicon (M1/M2/M3/M4).
Utilizes unified memory architecture (UMA) and Metal Performance Shaders via mlx-lm.
"""

import os
import time
from typing import Iterator, Optional

import psutil

from src.backend.base import BaseModelBackend, GenerationMetrics, GenerationResult

try:
    import mlx.core as mx
    from mlx_lm import generate as mlx_gen
    from mlx_lm import load
    from mlx_lm import stream_generate as mlx_stream
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False
    mx = None
    load = None
    mlx_gen = None
    mlx_stream = None


class MLXModelBackend(BaseModelBackend):
    """
    Native Apple Silicon execution engine using Apple's MLX framework.
    Demonstrates:
      - 4-bit group-wise quantized weight loading directly into Metal unified memory.
      - Zero-copy tensor sharing between CPU and Metal GPU / Neural Engine.
      - Metal memory tracking (get_active_memory & get_peak_memory).
      - Streaming generation so Time-To-First-Token (TTFT) can be measured.

    Not exercised in CI (MLX needs Apple Silicon).
    """

    def __init__(self, model_id: str = "mlx-community/Llama-3.2-3B-Instruct-4bit", max_tokens: int = 512, temperature: float = 0.2):
        super().__init__(model_id=model_id, max_tokens=max_tokens, temperature=temperature)
        self.model = None
        self.tokenizer = None
        self._process = psutil.Process(os.getpid())

    def load(self) -> None:
        if not MLX_AVAILABLE:
            raise RuntimeError(
                "MLX framework is not available in this environment. "
                "Apple MLX requires Apple Silicon (M-series chip) running macOS with `pip install mlx mlx-lm`. "
                "Please use the fallback LlamaModelBackend or MockModelBackend."
            )

        # Load model & tokenizer into unified memory with 4-bit weights
        self.model, self.tokenizer = load(
            self.model_id,
            tokenizer_config={"trust_remote_code": True}
        )
        self._is_loaded = True

    def _format_chat_prompt(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Format prompt using Llama-3 / ChatML template."""
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        sys = f"<|im_start|>system\n{system_prompt}<|im_end|>\n" if system_prompt else ""
        return f"{sys}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> GenerationResult:
        if not self._is_loaded:
            self.load()

        formatted_prompt = self._format_chat_prompt(prompt, system_prompt)
        start_time = time.perf_counter()
        first_token_time = None
        token_count = 0
        generated_chunks = []

        # Use streaming to accurately profile Time-To-First-Token (TTFT)
        for chunk in mlx_stream(
            self.model,
            self.tokenizer,
            prompt=formatted_prompt,
            max_tokens=self.max_tokens,
            temp=self.temperature
        ):
            if first_token_time is None:
                first_token_time = time.perf_counter()
            token_count += 1
            # Newer mlx-lm versions yield GenerationResponse objects instead of str.
            generated_chunks.append(getattr(chunk, "text", chunk))

        end_time = time.perf_counter()
        total_latency_ms = (end_time - start_time) * 1000
        ttft_ms = ((first_token_time or end_time) - start_time) * 1000
        # Decode throughput: tokens after the first, divided by the time after the first.
        decode_s = end_time - (first_token_time or end_time)
        tokens_per_sec = (token_count - 1) / decode_s if token_count > 1 and decode_s > 0 else 0.0

        # Query Metal unified memory stats if supported
        metal_peak_mb = None
        if mx and hasattr(mx, "metal") and hasattr(mx.metal, "get_peak_memory"):
            metal_peak_mb = mx.metal.get_peak_memory() / (1024 * 1024)

        metrics = GenerationMetrics(
            time_to_first_token_ms=round(ttft_ms, 2),
            tokens_per_second=round(tokens_per_sec, 2),
            total_tokens=token_count,
            total_latency_ms=round(total_latency_ms, 2),
            memory_rss_mb=round(self.get_memory_usage_mb(), 2),
            metal_peak_memory_mb=round(metal_peak_mb, 2) if metal_peak_mb is not None else None
        )

        return GenerationResult(
            text="".join(generated_chunks).strip(),
            metrics=metrics,
            backend="Apple MLX (Metal/ANE)",
            model_id=self.model_id
        )

    def stream_generate(self, prompt: str, system_prompt: Optional[str] = None) -> Iterator[str]:
        if not self._is_loaded:
            self.load()

        formatted_prompt = self._format_chat_prompt(prompt, system_prompt)
        for chunk in mlx_stream(
            self.model,
            self.tokenizer,
            prompt=formatted_prompt,
            max_tokens=self.max_tokens,
            temp=self.temperature
        ):
            yield getattr(chunk, "text", chunk)

    def get_memory_usage_mb(self) -> float:
        return self._process.memory_info().rss / (1024 * 1024)
