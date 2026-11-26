"""
Configuration and settings for the Private Intelligence On-Device RAG engine.
"""

from pathlib import Path

from pydantic import BaseModel, Field


class PrivacySettings(BaseModel):
    """Differential Privacy and PII scrubbing parameters."""
    epsilon: float = Field(default=0.75, description="Privacy budget epsilon for differential privacy noise injection")
    delta: float = Field(default=1e-5, description="Privacy budget delta (relaxed DP threshold)")
    noise_mechanism: str = Field(default="laplace", description="Noise mechanism: 'laplace' or 'gaussian'")
    enable_reversible_masking: bool = Field(default=True, description="Enable reversible token substitution for Tier 2 queries")
    max_privacy_budget: float = Field(default=10.0, description="Cumulative privacy budget before alerts/refresh")


class EdgeHardwareSettings(BaseModel):
    """On-device edge hardware and memory pressure limits."""
    max_ram_budget_mb: int = Field(default=2048, description="Target memory cap (MB) to avoid iOS/macOS jetsam termination")
    enable_kv_cache_pruning: bool = Field(default=True, description="Prune old KV-cache entries to respect edge memory bounds")
    max_context_tokens: int = Field(default=2048, description="Maximum context length for local SLM")
    quantization_bits: int = Field(default=4, description="Target weight quantization (4-bit group-wise)")
    prefer_metal: bool = Field(default=True, description="Prefer Metal / Apple Neural Engine when available")


class ModelSettings(BaseModel):
    """Model selection and fallback routing."""
    local_slm_model_id: str = Field(
        default="mlx-community/Llama-3.2-3B-Instruct-4bit",
        description="Local SLM identifier (Apple MLX or GGUF repo)"
    )
    fallback_gguf_path: str = Field(
        default="",
        description="Optional local GGUF path for llama.cpp fallback"
    )
    embedding_dimension: int = Field(default=384, description="Embedding dimension (hashed and MiniLM are both 384)")
    embedder: str = Field(
        default="hashed",
        description="'hashed' (default, offline hashed random projection) or 'minilm' "
                    "(sentence-transformers/all-MiniLM-L6-v2; needs requirements-optional.txt). "
                    "Overridden by the EMBEDDER environment variable.",
    )
    pcc_endpoint: str = Field(default="http://127.0.0.1:8765/v1/enclave/chat", description="Simulated Private Cloud Compute endpoint")
    pcc_model_id: str = Field(default="simulated-pcc", description="Name reported by the simulated PCC service (no model runs)")


class Settings(BaseModel):
    """Master application settings."""
    app_name: str = "Private Intelligence Context Engine"
    version: str = "1.0.0"
    base_dir: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = Path(__file__).resolve().parent.parent / "data"
    privacy: PrivacySettings = Field(default_factory=PrivacySettings)
    hardware: EdgeHardwareSettings = Field(default_factory=EdgeHardwareSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)


settings = Settings()
