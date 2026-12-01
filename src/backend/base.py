"""
Abstract Base Model Backend for On-Device SLM Inference.
"""

from abc import ABC, abstractmethod
from typing import Iterator, Optional

from pydantic import BaseModel, Field


class GenerationMetrics(BaseModel):
    """Latency and hardware profiling metrics for edge model generation."""
    time_to_first_token_ms: float = Field(default=0.0, description="Time from prompt submission to first generated token")
    tokens_per_second: float = Field(default=0.0, description="Average token generation throughput")
    total_tokens: int = Field(default=0, description="Total tokens generated in response")
    total_latency_ms: float = Field(default=0.0, description="Total wall-clock execution time")
    memory_rss_mb: float = Field(default=0.0, description="Resident Set Size (RAM) consumed")
    metal_peak_memory_mb: Optional[float] = Field(default=None, description="Peak Metal unified memory allocation (Apple Silicon only)")
    simulated: bool = Field(
        default=False,
        description="True when the numbers come from a mock/simulated component and are NOT real measurements",
    )


class GenerationResult(BaseModel):
    """The complete result of a model generation call."""
    text: str
    metrics: GenerationMetrics
    backend: str
    model_id: str


class BaseModelBackend(ABC):
    """Abstract interface defining on-device SLM execution."""

    def __init__(self, model_id: str, max_tokens: int = 512, temperature: float = 0.2):
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._is_loaded = False

    @abstractmethod
    def load(self) -> None:
        """Load model weights into memory (Metal unified buffer or RAM)."""
        pass

    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> GenerationResult:
        """Execute synchronous token generation with profiling metrics."""
        pass

    @abstractmethod
    def stream_generate(self, prompt: str, system_prompt: Optional[str] = None) -> Iterator[str]:
        """Yield generated tokens as a stream for real-time edge UI rendering."""
        pass

    @abstractmethod
    def get_memory_usage_mb(self) -> float:
        """Return the current resident set size (RSS) memory consumption in MB."""
        pass

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded
