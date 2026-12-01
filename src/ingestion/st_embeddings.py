"""
Optional learned embedder: sentence-transformers/all-MiniLM-L6-v2 (384-dim).

Install with ``pip install -r requirements-optional.txt``. The first use
downloads the model (about 90 MB) from Hugging Face; after that it runs
offline from the local cache. Select it with ``EMBEDDER=minilm``.

Tests never use this engine, so the test suite stays offline and fast.
"""

from typing import List

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SentenceTransformerEmbeddingEngine:
    """Same interface as LocalEmbeddingEngine, backed by a learned model."""

    name = "minilm"

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "EMBEDDER=minilm needs sentence-transformers. "
                "Run `pip install -r requirements-optional.txt`."
            ) from e
        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        self.dimension = self._model.get_sentence_embedding_dimension()

    def embed_text(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vecs.astype(np.float32)
