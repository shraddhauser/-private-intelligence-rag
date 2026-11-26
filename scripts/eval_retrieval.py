"""
Retrieval evaluation: Recall@3 and MRR for BM25-only, dense-only and hybrid
search, for each available embedder.

Usage:
    python -m scripts.eval_retrieval                      # hashed (+ minilm if installed)
    python -m scripts.eval_retrieval --embedders hashed
    python -m scripts.eval_retrieval --embedders hashed minilm

Reads tests/fixtures/retrieval_gold.json and writes results/retrieval_eval.json.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts._common import REPO_ROOT, RESULTS_DIR, run_metadata, write_json  # noqa: E402
from src.ingestion.embeddings import get_embedder  # noqa: E402
from src.ingestion.personal_data import PersonalContextLoader  # noqa: E402
from src.ingestion.vector_store import LocalHybridVectorStore  # noqa: E402

GOLD_PATH = REPO_ROOT / "tests" / "fixtures" / "retrieval_gold.json"
K = 3
HYBRID_ALPHA = 0.65  # same default as LocalHybridVectorStore.search
MODES = {"bm25_only": 0.0, "dense_only": 1.0, "hybrid": HYBRID_ALPHA}


def recall_at_k(ranked: List[str], relevant: List[str], k: int = K) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked: List[str], relevant: List[str]) -> float:
    for i, doc_id in enumerate(ranked, 1):
        if doc_id in relevant:
            return 1.0 / i
    return 0.0


def evaluate_store(store: LocalHybridVectorStore, queries: List[dict], alpha: float) -> Dict:
    n_docs = len(store.documents)
    per_query = []
    for q in queries:
        ranked = [r.doc_id for r in store.search(q["query"], top_k=n_docs, alpha=alpha)]
        per_query.append({
            "id": q["id"],
            "type": q["type"],
            "recall_at_3": recall_at_k(ranked, q["relevant"]),
            "rr": reciprocal_rank(ranked, q["relevant"]),
            "top3": ranked[:K],
        })

    def summarise(rows):
        n = len(rows)
        return {
            "n": n,
            "recall_at_3": round(sum(r["recall_at_3"] for r in rows) / n, 4) if n else None,
            "mrr": round(sum(r["rr"] for r in rows) / n, 4) if n else None,
        }

    by_type = {t: summarise([r for r in per_query if r["type"] == t]) for t in sorted({r["type"] for r in per_query})}
    return {"overall": summarise(per_query), "by_type": by_type, "per_query": per_query}


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Evaluate retrieval on the hand-written gold set.")
    parser.add_argument("--embedders", nargs="+", default=None, help="hashed and/or minilm")
    parser.add_argument("--out", default=str(RESULTS_DIR / "retrieval_eval.json"))
    args = parser.parse_args(argv)

    gold = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    queries = gold["queries"]
    docs = PersonalContextLoader().load_all()

    embedders = args.embedders
    skipped = {}
    if embedders is None:
        embedders = ["hashed"]
        try:
            import sentence_transformers  # noqa: F401
            embedders.append("minilm")
        except ImportError:
            skipped["minilm"] = "sentence-transformers not installed (pip install -r requirements-optional.txt)"

    results = {}
    for name in embedders:
        store = LocalHybridVectorStore(embedding_engine=get_embedder(name))
        store.add_documents(docs)
        results[name] = {mode: evaluate_store(store, queries, alpha) for mode, alpha in MODES.items()}

    payload = {
        "metadata": run_metadata("python -m scripts.eval_retrieval " + " ".join(argv or sys.argv[1:])),
        "dataset": {
            "corpus": "data/synthetic_personal_data/",
            "n_documents": len(docs),
            "gold_file": "tests/fixtures/retrieval_gold.json",
            "n_queries": len(queries),
        },
        "k": K,
        "hybrid_alpha": HYBRID_ALPHA,
        "skipped_embedders": skipped,
        "results": results,
    }
    out = write_json(Path(args.out), payload)

    print(f"Retrieval eval over {len(queries)} queries / {len(docs)} documents (k={K})")
    print(f"{'embedder':<8} {'mode':<11} {'Recall@3':>9} {'MRR':>7}   keyword R@3 / paraphrase R@3")
    for name, modes in results.items():
        for mode, r in modes.items():
            bt = r["by_type"]
            print(
                f"{name:<8} {mode:<11} {r['overall']['recall_at_3']:>9.3f} {r['overall']['mrr']:>7.3f}   "
                f"{bt.get('keyword', {}).get('recall_at_3', float('nan')):.3f} / "
                f"{bt.get('paraphrase', {}).get('recall_at_3', float('nan')):.3f}"
            )
    for name, why in skipped.items():
        print(f"skipped {name}: {why}")
    print(f"Wrote {out}")
    return payload


if __name__ == "__main__":
    main()
