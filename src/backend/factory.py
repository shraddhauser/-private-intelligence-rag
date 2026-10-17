"""
Hardware and Platform Detection Factory for On-Device SLM Backends.
"""

import os
import platform
import logging
from src.backend.base import BaseModelBackend
from src.backend.mlx_backend import MLXModelBackend, MLX_AVAILABLE
from src.backend.llama_backend import LlamaModelBackend

logger = logging.getLogger("private_intelligence.backend")


def get_backend(
    model_id: str = "mlx-community/Llama-3.2-3B-Instruct-4bit",
    max_tokens: int = 512,
    temperature: float = 0.2
) -> BaseModelBackend:
    """
    Select and initialize the optimal on-device backend based on current hardware.

    Routing Strategy:
      1. Check explicitly requested BACKEND_TYPE env var ('mlx' or 'llama').
      2. If on Apple Silicon (macOS + arm64) and MLX is installed -> MLXModelBackend.
      3. Otherwise -> LlamaModelBackend (Universal cross-platform engine).
    """
    backend_override = os.environ.get("BACKEND_TYPE", "").lower().strip()
    is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"

    if backend_override == "mlx":
        if not MLX_AVAILABLE:
            logger.warning("BACKEND_TYPE=mlx requested, but mlx is not installed. Falling back to Llama backend.")
            return LlamaModelBackend(model_id=model_id, max_tokens=max_tokens, temperature=temperature)
        return MLXModelBackend(model_id=model_id, max_tokens=max_tokens, temperature=temperature)

    if backend_override == "llama":
        return LlamaModelBackend(model_id=model_id, max_tokens=max_tokens, temperature=temperature)

    # Automatic detection
    if is_apple_silicon and MLX_AVAILABLE:
        logger.info("Apple Silicon detected with MLX support. Initializing native Metal MLX backend.")
        return MLXModelBackend(model_id=model_id, max_tokens=max_tokens, temperature=temperature)

    logger.info("Initializing universal edge Llama backend.")
    return LlamaModelBackend(model_id=model_id, max_tokens=max_tokens, temperature=temperature)
