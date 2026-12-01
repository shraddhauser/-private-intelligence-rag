"""
Hashed-vector embedding engine (the default, dependency-free "dense" side).

This is NOT a learned embedding model. It hashes word unigrams, bigrams and
character 3-grams into 1024 buckets and applies a fixed random projection down
to 384 dimensions. It captures lexical and sub-word overlap, not meaning, so
paraphrases with no shared words are not matched.

For a real semantic embedder set ``EMBEDDER=minilm`` (see
``src/ingestion/st_embeddings.py``). Use ``get_embedder()`` to pick one.
"""

import os
import re
import zlib
from typing import List, Optional

import numpy as np

VALID_EMBEDDERS = ("hashed", "minilm")


def _stable_hash(text: str) -> int:
    # Python's built-in hash() is salted per process (PYTHONHASHSEED), which made
    # vectors differ between runs. crc32 is stable across processes and machines.
    return zlib.crc32(text.encode("utf-8"))


def get_embedder(name: Optional[str] = None, dimension: int = 384):
    """
    Return the embedding engine named by ``name``, the ``EMBEDDER`` environment
    variable, or ``config.settings`` (default ``"hashed"``).
    """
    if name is None:
        name = os.environ.get("EMBEDDER")
    if name is None:
        from config.settings import settings
        name = settings.model.embedder
    name = name.lower().strip()
    if name == "hashed":
        return LocalEmbeddingEngine(dimension=dimension)
    if name == "minilm":
        from src.ingestion.st_embeddings import SentenceTransformerEmbeddingEngine
        return SentenceTransformerEmbeddingEngine()
    raise ValueError(f"Unknown embedder {name!r}; expected one of {VALID_EMBEDDERS}")


class LocalEmbeddingEngine:
    """
    Hashed random-projection embedder.
    Produces deterministic 384-dimensional L2-normalised vectors with no model
    weights and no network access.
    """

    name = "hashed"

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        # Fixed seed so the projection (and therefore every vector) is reproducible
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
            h1 = _stable_hash(token) % 1024
            sparse_vec[h1] += 1.0
            # Bi-grams
            if i < len(tokens) - 1:
                h2 = _stable_hash(f"{token}_{tokens[i+1]}") % 1024
                sparse_vec[h2] += 1.5
            # Character 3-grams for subword matching
            for c in range(len(token) - 2):
                h3 = _stable_hash(token[c:c+3]) % 1024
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
