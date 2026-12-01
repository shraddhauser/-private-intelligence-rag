# Testing

```bash
pytest                         # 93 passed, 10 xfailed, about 2 s
pytest --cov --cov-report=term # with coverage
ruff check .                   # lint (same as CI)
```

Everything runs offline on a CPU: no model weights, no GPU, no API keys. `tests/conftest.py` forces the mock backend and the hashed embedder and clears `GGUF_MODEL_PATH`, `CLOUD_BACKEND` and `CLOUD_API_KEY`, so a developer's local settings cannot leak into a run. Tests that would need weights or take long must be marked `@pytest.mark.requires_weights` or `@pytest.mark.slow`; both are skipped by default (`pyproject.toml`). None exist yet.

**Coverage:** 82% of statements in `src/` and `scripts/` (1509 statements, 278 missed), measured with `pytest --cov` on 2026-11-26. The main uncovered code is the interactive CLI loop, the MLX backend (needs Apple Silicon) and the optional MiniLM embedder (needs `sentence-transformers`).

**Expected failures:** the 10 `xfail` tests are PII inputs the regex scrubber is known to miss. They use `strict=True`: if a change makes one pass, the run fails until the marker is removed, so the list of limitations in `THREAT_MODEL.md` stays true.

## Test files

| File | Tests | What it covers | Why it matters |
|---|---|---|---|
| `tests/test_backend.py` | 2 | Factory returns a backend; mock generation returns text and metrics with `simulated=True` and a `[SIMULATED]` prefix | The mock can never pass as a real model |
| `tests/test_privacy.py` | 3 | Vault round trip; scrubber removes email, phone, amount; DP report values | Original core privacy checks |
| `tests/test_routing.py` | 3 | Tier 1 personal, Tier 2 world knowledge, Tier 2 hybrid | Original routing checks |
| `tests/test_vector_store.py` | 2 | Loader reads all three sources; hybrid search finds the oncology appointment | Original retrieval checks |
| `tests/test_workflow.py` | 2 | Tier 1 and Tier 2 end to end, tokens restored in the answer | Original pipeline checks |
| `tests/unit/test_pii_scrubber_edge.py` | 16 | Same entity → same token; numbered tokens; no-PII text unchanged; empty and 10k-char input; Unicode names; Indian mobile, Aadhaar-style, PAN | Edge cases and Indian formats |
| `tests/unit/test_vault_roundtrip.py` | 2 | Hypothesis property: `restore(scrub(x)) == x`, and no raw email/phone survives, over generated texts | Reversibility on inputs nobody wrote by hand |
| `tests/unit/test_leak_guard.py` | 5 | Simulated PCC rejects raw email, phone, SSN; accepts tokenised text; HTTP endpoint returns 400/200 | Last line of defence at the boundary |
| `tests/unit/test_attestation.py` | 6 | Valid report passes; old report for a new nonce, reused nonce, tampered signature, wrong image hash, expired report all fail | The client-side checks of the simulated attestation |
| `tests/unit/test_dp.py` | 5 | Laplace variance matches 2(Δ/ε)² and scales with 1/ε² (2,000 samples); spending past the budget raises; exact budget allowed; reset restores it | DP mechanism and budget accounting |
| `tests/unit/test_bm25.py` | 3 | A term only in doc B ranks B first; common term has lower IDF than a rare one; hybrid keeps the exact match | BM25 correctness |
| `tests/unit/test_router_edge.py` | 8 | Empty, whitespace, mixed, very long and non-English queries all give a valid decision | Router never crashes |
| `tests/unit/test_backend_selection.py` | 6 | Explicit mock; unknown name rejected; auto falls back to mock with a SIMULATED warning; MLX missing raises; llama without a file raises; llama path with a fake `Llama` | Backend selection and the real llama.cpp code path without weights |
| `tests/unit/test_cloud_client.py` | 6 | Real-API client sends only the scrubbed prompt with the right headers; raw PII is blocked before any request; HTTP errors propagate; missing key; factory; workflow restores tokens and reports no attestation | Optional real cloud call, fully mocked |
| `tests/unit/test_scripts.py` | 11 | Recall@k and MRR maths; retrieval and leakage evals write valid JSON; gold IDs exist; percentile/TTFT/decode-TPS maths; `benchmark_real` end to end with a fake `llama_cpp`; README results block is up to date | Measurement scripts produce what the README quotes |
| `tests/integration/test_workflow_trace.py` | 3 | Tier 2 steps in exact order; the captured cloud request contains no corpus email/phone or the queried name; Tier 1 never calls the cloud | End-to-end privacy property on the real pipeline |
| `tests/integration/test_cli_smoke.py` | 2 | CLI benchmark prints the SIMULATED banner on the mock; CLI flags parse | Honest labelling in the user-facing output |
| `tests/adversarial/test_pii_attacks.py` | 18 | PII split across lines, obfuscated emails, mixed-separator phones, names without titles, a gate code after a keyword phrase (10 are known misses) | Records what the scrubber cannot do |

## Fixtures

| File | Used by |
|---|---|
| `tests/fixtures/retrieval_gold.json` | `scripts/eval_retrieval.py` (32 queries with expected document IDs) |
| `tests/fixtures/pii_cases.json` | `scripts/leakage_eval.py` (53 cases, fictional data) |
| `tests/fixtures/bench_prompts.json` | `scripts/benchmark_real.py` (5 prompts and a shared system prompt) |
