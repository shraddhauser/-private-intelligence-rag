"""BM25 behaviour on a tiny corpus."""

from src.ingestion.personal_data import ContextDocument
from src.ingestion.vector_store import LocalHybridVectorStore


def _toy_store():
    store = LocalHybridVectorStore()
    store.add_documents([
        ContextDocument(doc_id="A", text="the cat sat on the mat", source_type="note"),
        ContextDocument(doc_id="B", text="the zebra ran across the plain", source_type="note"),
        ContextDocument(doc_id="C", text="the dog slept on the sofa", source_type="note"),
    ])
    return store


def test_term_only_in_doc_b_ranks_b_first():
    results = _toy_store().search("zebra", top_k=3, alpha=0.0)  # BM25 only
    assert results[0].doc_id == "B"
    assert results[0].lexical_score == 1.0
    assert all(r.lexical_score == 0.0 for r in results[1:])


def test_common_term_has_lower_idf_than_rare_term():
    store = _toy_store()
    assert store.idf("the") < store.idf("zebra")
    assert store.idf("never-seen") == 0.0


def test_hybrid_still_prefers_exact_match():
    results = _toy_store().search("zebra", top_k=3)  # default hybrid alpha
    assert results[0].doc_id == "B"
