# Changelog

## [Unreleased] - revamp

### Fixed (honesty)
- Latency numbers no longer come from `time.sleep()`. The weight-free fallback moved out of `LlamaModelBackend` into `MockModelBackend`, which labels its output `[SIMULATED]` and sets `GenerationMetrics.simulated = True`. The Tier 2 path no longer hard-codes 65 tok/s.
- `src/cli/benchmark.py` prints "SIMULATED BACKEND — latency numbers are not measurements" and hides TTFT/TPS on the mock, and computes PII leftovers instead of printing a constant "0% leakage".
- PCC and attestation are labelled as simulations; "70B" and "attested cloud enclave" wording removed.
- Synthetic data uses only fictional people and `example.*` domains.

### Fixed (bugs)
- Hashed embeddings used Python's salted `hash()`, so vectors changed between runs; now `zlib.crc32`.
- Attestation did not check the image hash and accepted a reused nonce.
- The DP engine silently spent past its budget; it now raises `PrivacyBudgetExceeded`.
- Names with non-ASCII letters were half scrubbed ("José" → "<PERSON_1>é").
- The CLI dropped `[...]` text from answers because Rich read it as markup.

### Added
- Scrubber patterns for Indian mobile numbers, Aadhaar-style numbers and PAN.
- Optional MiniLM embedder (`EMBEDDER=minilm`) and `requirements-optional.txt`.
- Optional real OpenAI-compatible cloud backend for Tier 2 (`--cloud openai`).
- `scripts/benchmark_real.py`, `scripts/eval_retrieval.py`, `scripts/leakage_eval.py`, `scripts/update_readme_results.py`, `scripts/render_cli_screens.py`, with results in `results/`.
- CLI flags `--backend`, `--model`, `--cloud`.
- Tests: 12 → 93 passing plus 10 strict xfails (known scrubber misses).
- `pyproject.toml`, pinned requirements, `requirements-dev.txt`, ruff + pre-commit, GitHub Actions CI, dependabot, MIT licence, docs.

## [1.0.0-pre] - initial implementation
- First version of the pipeline (commit `0240916`).
