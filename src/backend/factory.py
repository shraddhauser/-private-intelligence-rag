"""
Backend selection.

Order of precedence:
  1. An explicit ``backend`` argument ("mock", "llama" or "mlx").
  2. The ``BACKEND_TYPE`` environment variable (same values).
  3. Automatic: MLX on Apple Silicon with mlx installed; otherwise llama.cpp
     when a GGUF path is available and llama-cpp-python is installed;
     otherwise the clearly labeled ``MockModelBackend``.

The chosen backend is always logged.
"""

import logging
import os
import platform
from typing import Optional

from src.backend.base import BaseModelBackend
from src.backend.llama_backend import LlamaModelBackend
from src.backend.mlx_backend import MLX_AVAILABLE, MLXModelBackend
from src.backend.mock_backend import MockModelBackend

logger = logging.getLogger("private_intelligence.backend")

VALID_BACKENDS = ("mock", "llama", "mlx")
DEFAULT_MLX_MODEL_ID = "mlx-community/Llama-3.2-3B-Instruct-4bit"


def get_backend(
    model_id: str = DEFAULT_MLX_MODEL_ID,
    max_tokens: int = 512,
    temperature: float = 0.2,
    backend: Optional[str] = None,
    model_path: Optional[str] = None,
) -> BaseModelBackend:
    """Return the backend to use, and log which one was chosen."""
    choice = (backend or os.environ.get("BACKEND_TYPE", "")).lower().strip()
    gguf_path = model_path or os.environ.get("GGUF_MODEL_PATH")
    is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"

    if choice and choice not in VALID_BACKENDS:
        raise ValueError(f"Unknown backend {choice!r}; expected one of {VALID_BACKENDS}")

    if choice == "mock":
        selected = MockModelBackend(max_tokens=max_tokens, temperature=temperature)
    elif choice == "mlx":
        if not MLX_AVAILABLE:
            raise RuntimeError("Backend 'mlx' requested, but mlx / mlx-lm is not installed (Apple Silicon only).")
        selected = MLXModelBackend(model_id=model_id, max_tokens=max_tokens, temperature=temperature)
    elif choice == "llama":
        selected = LlamaModelBackend(
            model_id=os.path.basename(gguf_path) if gguf_path else "unset.gguf",
            gguf_path=gguf_path,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    elif is_apple_silicon and MLX_AVAILABLE:
        selected = MLXModelBackend(model_id=model_id, max_tokens=max_tokens, temperature=temperature)
    elif LlamaModelBackend.can_load(gguf_path):
        selected = LlamaModelBackend(
            model_id=os.path.basename(gguf_path),
            gguf_path=gguf_path,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    else:
        selected = MockModelBackend(max_tokens=max_tokens, temperature=temperature)

    if isinstance(selected, MockModelBackend):
        logger.warning(
            "Using MockModelBackend (SIMULATED): no model is loaded and latency numbers are not measurements."
        )
    else:
        logger.info("Using %s (model: %s)", selected.__class__.__name__, selected.model_id)
    return selected
