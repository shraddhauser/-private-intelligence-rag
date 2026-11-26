"""The measurement scripts run offline and produce well-formed results."""

import json
import sys
import types

import pytest

from scripts import benchmark_real, eval_retrieval, leakage_eval, update_readme_results


def test_retrieval_metrics():
    assert eval_retrieval.recall_at_k(["a", "b", "c", "d"], ["c"]) == 1.0
    assert eval_retrieval.recall_at_k(["a", "b", "c", "d"], ["d"]) == 0.0
    assert eval_retrieval.recall_at_k(["a", "b", "c"], ["a", "z"]) == 0.5
    assert eval_retrieval.reciprocal_rank(["a", "b", "c"], ["b"]) == 0.5
    assert eval_retrieval.reciprocal_rank(["a", "b", "c"], ["z"]) == 0.0


def test_eval_retrieval_writes_results(tmp_path):
    out = tmp_path / "retrieval.json"
    payload = eval_retrieval.main(["--embedders", "hashed", "--out", str(out)])
    saved = json.loads(out.read_text())
    assert saved["dataset"]["n_queries"] == payload["dataset"]["n_queries"] >= 30
    for mode in ("bm25_only", "dense_only", "hybrid"):
        r = saved["results"]["hashed"][mode]["overall"]
        assert 0.0 <= r["recall_at_3"] <= 1.0
        assert 0.0 <= r["mrr"] <= 1.0


def test_gold_ids_exist(personal_docs):
    gold = json.loads(eval_retrieval.GOLD_PATH.read_text())
    ids = {d.doc_id for d in personal_docs}
    for q in gold["queries"]:
        assert set(q["relevant"]) <= ids, q["id"]


def test_leakage_eval_writes_results(tmp_path):
    out = tmp_path / "leak.json"
    payload = leakage_eval.main(["--out", str(out)])
    assert payload["dataset"]["n_cases"] >= 50
    o = payload["overall"]
    assert o["caught"] + o["missed"] == o["pii_entities"]
    # Regression guard: every 'standard' case is currently caught.
    assert payload["by_category"]["standard"]["missed"] == 0


def test_leakage_fragments_flag_partial_scrub():
    assert "José" in leakage_eval.fragments("José Álvarez", "PERSON")
    assert "0192" in leakage_eval.fragments("415-555-0192", "PHONE")
    assert "ana.lopez" in leakage_eval.fragments("ana.lopez@example.com", "EMAIL")


# ---- benchmark_real (no model: fake llama_cpp) -------------------------------

def test_percentile_and_summary():
    xs = [float(i) for i in range(1, 11)]
    assert benchmark_real.percentile(xs, 50) == pytest.approx(5.5)
    assert benchmark_real.percentile(xs, 95) == pytest.approx(9.55)
    s = benchmark_real.summarize(xs)
    assert s["median"] == 5.5 and s["n"] == 10


def test_time_stream_uses_tokens_after_first():
    ticks = iter([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])  # start, 4 tokens, end
    r = benchmark_real.time_stream(["a", "b", "c", "d"], clock=lambda: next(ticks))
    assert r["ttft_ms"] == pytest.approx(100.0)
    assert r["tokens"] == 4
    assert r["decode_tps"] == pytest.approx(3 / 0.3)  # 3 tokens after the first, over 0.3 s


def test_time_stream_empty():
    r = benchmark_real.time_stream([], clock=iter([0.0, 1.0]).__next__)
    assert r["tokens"] == 0 and r["ttft_ms"] is None


class _FakeLlama:
    resets = 0

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def reset(self):
        _FakeLlama.resets += 1

    def create_chat_completion(self, messages, max_tokens, temperature, stream):
        assert stream is True
        for tok in ["Hello", " there", "!"]:
            yield {"choices": [{"delta": {"content": tok}}]}


def test_benchmark_real_end_to_end_with_fake_llama(tmp_path, monkeypatch):
    monkeypatch.setattr(_FakeLlama, "resets", 0)
    fake = types.ModuleType("llama_cpp")
    fake.Llama = _FakeLlama
    fake.__version__ = "fake"
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    monkeypatch.setattr(benchmark_real, "RESULTS_DIR", tmp_path)
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"\0" * 1024)

    payload = benchmark_real.main(["--model", str(model), "--runs", "3", "--label", "test", "--prefix-cache-test"])

    saved = json.loads((tmp_path / "benchmark_test.json").read_text())
    assert saved["simulated"] is False
    assert saved["settings"]["warmup_runs_discarded"] == 2
    assert saved["cold_prefill"]["ttft_ms"]["n"] == 3
    assert len(saved["cold_prefill"]["runs"]) == 5  # 2 warm-up + 3 measured
    assert saved["model"]["size_bytes"] == 1024
    assert saved["prefix_cache_reuse"] is not None
    assert _FakeLlama.resets == 5  # reset only in the cold series
    assert payload["hardware"]["threads_used"] >= 1


def test_readme_table_renders_a_benchmark_file(tmp_path, monkeypatch):
    test_benchmark_real_end_to_end_with_fake_llama(tmp_path, monkeypatch)
    monkeypatch.setattr(update_readme_results, "RESULTS_DIR", tmp_path)
    block = "\n".join(update_readme_results.benchmark_section())
    assert "results/benchmark_test.json" in block
    assert "TODO(measure)" not in block


def test_readme_results_block_is_up_to_date():
    assert update_readme_results.main(["--check"]) == 0
