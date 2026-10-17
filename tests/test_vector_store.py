"""
Tests for local hybrid vector store and ingestion.
"""

from src.ingestion.personal_data import PersonalContextLoader, ContextDocument
from src.ingestion.vector_store import LocalHybridVectorStore


def test_personal_context_loader():
    loader = PersonalContextLoader()
    docs = loader.load_all()
    assert len(docs) >= 10
    categories = {d.source_type for d in docs}
    assert "calendar" in categories
    assert "notification" in categories
    assert "note" in categories


def test_hybrid_search():
    loader = PersonalContextLoader()
    docs = loader.load_all()
    store = LocalHybridVectorStore()
    store.add_documents(docs)

    results = store.search("Dr. Sarah Jenkins oncology appointment", top_k=2)
    assert len(results) > 0
    top = results[0]
    assert "Sarah Jenkins" in top.text or "Oncology" in top.text
    assert top.combined_score > 0.0
