"""
Hybrid Local Vector Store combining Dense Vector Similarity and Lexical BM25 Matching.
Runs completely in-memory with zero cloud connectivity.
"""

import math
import re
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel

from src.ingestion.embeddings import LocalEmbeddingEngine, get_embedder
from src.ingestion.personal_data import ContextDocument


class SearchResult(BaseModel):
    """Result of a hybrid retrieval query."""
    doc_id: str
    text: str
    source_type: str
    timestamp: Optional[str] = None
    sensitivity: str
    dense_score: float
    lexical_score: float
    combined_score: float
    metadata: Dict[str, Any]


class LocalHybridVectorStore:
    """
    On-device Hybrid Vector Engine.
    Combines:
      - Dense cosine similarity (hashed vectors by default, or MiniLM; see get_embedder)
      - Lexical BM25 ranking (exact keyword preservation)

    search(alpha=1.0) is dense-only and search(alpha=0.0) is BM25-only.
    """

    def __init__(self, embedding_engine: Optional[LocalEmbeddingEngine] = None):
        self.embedder = embedding_engine or get_embedder()
        self.documents: Dict[str, ContextDocument] = {}
        self.embeddings: Dict[str, np.ndarray] = {}
        self.doc_tokens: Dict[str, List[str]] = {}
        self.doc_lengths: Dict[str, int] = {}
        self.avg_doc_len: float = 0.0
        self.inverted_index: Dict[str, List[str]] = {}

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\b[a-z0-9_-]+\b", text.lower())

    def add_documents(self, docs: List[ContextDocument]) -> None:
        """Index a list of ContextDocuments into the local store."""
        for doc in docs:
            self.documents[doc.doc_id] = doc
            vec = self.embedder.embed_text(doc.text)
            self.embeddings[doc.doc_id] = vec

            tokens = self._tokenize(doc.text)
            self.doc_tokens[doc.doc_id] = tokens
            self.doc_lengths[doc.doc_id] = len(tokens)

            for token in set(tokens):
                if token not in self.inverted_index:
                    self.inverted_index[token] = []
                self.inverted_index[token].append(doc.doc_id)

        if self.doc_lengths:
            self.avg_doc_len = sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def idf(self, token: str) -> float:
        """BM25 inverse document frequency (0.0 for an unseen token)."""
        if token not in self.inverted_index:
            return 0.0
        n_docs = len(self.documents)
        df = len(self.inverted_index[token])
        return math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def _compute_bm25_score(self, query_tokens: List[str], doc_id: str, k1: float = 1.5, b: float = 0.75) -> float:
        """Compute BM25 score for a document given query tokens."""
        score = 0.0
        doc_tokens = self.doc_tokens.get(doc_id, [])
        doc_len = self.doc_lengths.get(doc_id, 0)

        for token in query_tokens:
            if token not in self.inverted_index:
                continue
            idf = self.idf(token)
            tf = doc_tokens.count(token)
            denom = tf + k1 * (1.0 - b + b * (doc_len / (self.avg_doc_len or 1.0)))
            score += idf * ((tf * (k1 + 1.0)) / (denom or 1.0))

        return score

    def search(
        self,
        query: str,
        top_k: int = 3,
        alpha: float = 0.65,
        source_filter: Optional[str] = None
    ) -> List[SearchResult]:
        """
        Execute hybrid search:
          combined_score = alpha * dense_score + (1 - alpha) * normalized_bm25_score
        """
        if not self.documents:
            return []

        query_vec = self.embedder.embed_text(query)
        query_tokens = self._tokenize(query)

        raw_results = []
        max_bm25 = 0.0001
        bm25_scores = {}

        for doc_id, doc in self.documents.items():
            if source_filter and doc.source_type != source_filter:
                continue

            # Dense Cosine Similarity (dot product on normalized unit vectors)
            dense_sim = float(np.dot(query_vec, self.embeddings[doc_id]))
            dense_score = max(0.0, (dense_sim + 1.0) / 2.0)  # scale to [0, 1]

            # BM25 score
            bm25 = self._compute_bm25_score(query_tokens, doc_id)
            bm25_scores[doc_id] = bm25
            if bm25 > max_bm25:
                max_bm25 = bm25

            raw_results.append((doc_id, dense_score, bm25))

        final_results: List[SearchResult] = []
        for doc_id, dense_score, raw_bm25 in raw_results:
            normalized_bm25 = raw_bm25 / max_bm25
            combined = (alpha * dense_score) + ((1.0 - alpha) * normalized_bm25)
            doc = self.documents[doc_id]

            final_results.append(
                SearchResult(
                    doc_id=doc_id,
                    text=doc.text,
                    source_type=doc.source_type,
                    timestamp=doc.timestamp,
                    sensitivity=doc.sensitivity,
                    dense_score=round(dense_score, 4),
                    lexical_score=round(normalized_bm25, 4),
                    combined_score=round(combined, 4),
                    metadata=doc.metadata
                )
            )

        final_results.sort(key=lambda r: r.combined_score, reverse=True)
        return final_results[:top_k]
