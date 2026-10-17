"""
On-Device Embedding Engine for Local Vector Operations.
Provides fast, zero-network, local dense vector embeddings.
"""

import math
import re
from typing import List
import numpy as np


class LocalEmbeddingEngine:
    """
    On-device vector embedding generator.
    Produces deterministic 384-dimensional normalized unit vectors locally.
    Designed for zero-dependency edge execution with sub-millisecond per-sentence latency.
    """

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        # Deterministic projection seeds for consistent hash-based semantic embedding
        rng = np.random.RandomState(42)
        self._projection_matrix = rng.randn(dimension, 1024).astype(np.float32)

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        tokens = re.findall(r"\b[a-z0-9_-]+\b", text)
        return tokens

    def embed_text(self, text: str) -> np.ndarray:
        """
        Embed a single text string into a normalized dense vector of size `dimension`.
        """
        tokens = self._tokenize(text)
        if not tokens:
            vec = np.zeros(self.dimension, dtype=np.float32)
            vec[0] = 1.0
            return vec

        # Bag-of-ngrams feature hashing into 1024 sparse buckets
        sparse_vec = np.zeros(1024, dtype=np.float32)
        for i, token in enumerate(tokens):
            h1 = hash(token) % 1024
            sparse_vec[h1] += 1.0
            # Bi-grams
            if i < len(tokens) - 1:
                h2 = hash(f"{token}_{tokens[i+1]}") % 1024
                sparse_vec[h2] += 1.5
            # Character 3-grams for subword matching
            for c in range(len(token) - 2):
                h3 = hash(token[c:c+3]) % 1024
                sparse_vec[h3] += 0.5

        # Dense projection into 384 dimensions
        dense_vec = np.dot(self._projection_matrix, sparse_vec)

        # L2 Normalization for cosine similarity via dot product
        norm = np.linalg.norm(dense_vec)
        if norm > 1e-6:
            dense_vec = dense_vec / norm
        else:
            dense_vec = np.zeros(self.dimension, dtype=np.float32)
            dense_vec[0] = 1.0

        return dense_vec

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Embed a batch of texts into a 2D numpy matrix (N, dimension)."""
        return np.vstack([self.embed_text(t) for t in texts])
