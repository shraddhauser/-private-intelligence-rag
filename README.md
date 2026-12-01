<p align="center"><img src="docs/images/banner.svg" alt="Private Intelligence RAG" width="100%"></p>

<p align="center">
  <a href="https://github.com/shraddhauser/-private-intelligence-rag/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/shraddhauser/-private-intelligence-rag/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-A78BFA">
</p>

**A privacy-first personal-assistant pipeline: local retrieval + local SLM, with reversible PII scrubbing before any cloud call.**

Private Intelligence answers questions over a user's calendar, notes and notifications. Personal questions are answered on the device by a small quantized model; harder questions go to a cloud model only after names, emails, phone numbers, IDs and other personal details have been swapped for placeholder tokens, which are swapped back on the device afterwards. It is a solo **prototype** that runs on synthetic data. The cloud side (modelled on Apple Private Cloud Compute) is **simulated** by default; an optional real OpenAI-compatible API can be plugged in. Headline result: on a 53-case PII test set the scrubber removed 43 of 57 PII values, including all 27 in the standard cases but only 4 of 17 in the adversarial ones (source: `results/leakage_eval.json`, produced by `python -m scripts.leakage_eval`).

## Demo

<!-- TODO(record): docs/images/demo.gif (10-20 s, <= 8 MB): `python -m src.cli.main`, one Tier 1 query (preset 2), one Tier 2 query (preset 4) showing the scrub/restore table, then the benchmark_real table. -->

Terminal captures of the real CLI output (mock backend, regenerate with `python -m scripts.render_cli_screens`):

| Tier 1: answered on the device | Tier 2: scrubbed, sent to the (simulated) cloud, restored |
|---|---|
| ![Tier 1 query](docs/images/screenshot-tier1.svg) | ![Tier 2 query](docs/images/screenshot-tier2.svg) |

## The problem

A useful assistant needs your personal context: who your doctor is, when your flight leaves, what your landlord's number is. Sending that context to a cloud model leaks it to logs, vendors and anyone who compromises them. Small on-device models keep data local but are weaker at long reasoning or coding. This project explores the middle path: keep personal retrieval and simple answers local, and when the cloud is needed, send only a pseudonymised prompt that the device can reverse.

## What I built

This is a solo project. I designed and wrote the whole pipeline: the tier router, the BM25 + dense hybrid store, the reversible PII scrubber and entity vault, the differential-privacy accounting, the simulated PCC service and attestation flow, the pluggable model backends (llama.cpp, MLX, mock), the CLI, the evaluation scripts and the test suite.

## Architecture

```mermaid
flowchart LR
    Q([Query]) --> R{Tier router<br/>rule-based}
    R -->|Tier 1: personal| RET[Hybrid retrieval<br/>BM25 + dense]
    RET --> SLM[Local SLM<br/>llama.cpp / MLX / mock]
    SLM --> A([Answer])
    R -->|Tier 2: heavy reasoning| RET2[Hybrid retrieval]
    RET2 --> S[PII scrubber<br/>+ entity vault]
    S -->|tokens only| C[Cloud service<br/>simulated PCC or real API]
    C --> RS[Restore tokens<br/>on device]
    RS --> A
```

1. `router/classifier.py` sends a query to Tier 1 (local) or Tier 2 (cloud) using keyword rules ([routing table](docs/ARCHITECTURE.md#tier-routing-rules)).
2. Both tiers retrieve the top local records with `LocalHybridVectorStore` (BM25 blended with a dense score); Laplace noise is applied to the scores for epsilon-budget accounting.
3. Tier 1 builds a prompt from those records and runs the local backend. Nothing leaves the process.
4. Tier 2 replaces PII in the query and context with tokens like `<PERSON_1>`, keeps the mapping in an in-memory vault, and sends only the tokenised prompt. The cloud service refuses any payload that still contains a raw email, phone or SSN.
5. The simulated service returns a signed report that the client checks (nonce, image hash, HMAC signature), then the device restores the tokens in the answer.

Full diagram and step-by-step trace: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

| Layer | Technology | Why chosen |
|---|---|---|
| Local model | llama-cpp-python (GGUF, Q4_K_M) | Runs a 4-bit 3B model on an ordinary CPU on Windows, Linux and macOS |
| Local model (Mac) | MLX / mlx-lm | Native Apple Silicon path using unified memory |
| Lexical retrieval | BM25 (own implementation) | Exact matches for names, codes and IDs; easy to explain and test |
| Dense retrieval | Hashed random projection (default) or all-MiniLM-L6-v2 (optional) | Default has no weights and no network, so tests stay offline; MiniLM adds real semantic matching |
| PII handling | Regex scrubber + in-memory token vault | Deterministic, reversible and fast; limitations are measured |
| Privacy accounting | Laplace mechanism with an epsilon budget | Demonstrates calibrated noise and budget refusal |
| Cloud boundary | FastAPI simulated PCC; optional OpenAI-compatible client (httpx) | Lets Tier 2 run end to end without keys; a real API can be swapped in behind the same interface |
| Data models | Pydantic v2 | Typed state passed between pipeline steps |
| CLI | Rich | Readable tables for traces, vault contents and metrics |
| Tests | pytest, hypothesis, pytest-cov | Unit, property, adversarial and integration tests, all offline |

## Key features

What is real and what is simulated:

| Component | Status |
|---|---|
| Tier routing | Real, **rule-based** (regex keyword signals, not a learned classifier) |
| BM25 retrieval | Real |
| Dense retrieval | Default is **hashed random projection** (lexical/sub-word overlap, not meaning). Real MiniLM embedder is optional (`EMBEDDER=minilm`) |
| Local SLM | Real when a GGUF model (llama.cpp) or MLX is available. Otherwise the **mock backend**: templated text starting with `[SIMULATED]`, no latency reported |
| PII scrubbing and restoration | Real (regex), including Indian phone, Aadhaar-style and PAN formats |
| Differential privacy | Real Laplace mechanism and budget, applied to retrieval scores. The noisy scores are recorded in the trace, not used for ranking |
| Private Cloud Compute | **Simulated**: templated responses, no model, no network |
| Attestation | **Simulated attestation flow (nonce + signature) modelled on Apple Private Cloud Compute**, using a shared demo HMAC key. It proves nothing about real hardware |
| Real cloud call | Optional (`--cloud openai`, any OpenAI-compatible API such as OpenAI or Gemini). No attestation is possible there |

- `--backend mock|llama|mlx`, `--model PATH` and `--cloud simulated|openai` flags; the active backend is printed at startup.
- Measurement scripts that write JSON to `results/`, and a generator that builds the Results section below from those files.
- **(planned)** Learned NER for names without a title, and handling of obfuscated emails (see limitations).

## Results

Only numbers produced by scripts in this repo appear here. Limitations are listed right after the tables.

<!-- RESULTS:START (generated by scripts/update_readme_results.py; do not edit by hand) -->

### On-device generation (llama.cpp, real model)

`TODO(measure)`: no benchmark has been committed yet. Run on a real machine with a GGUF model:

```bash
python -m scripts.benchmark_real --model models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --runs 20 --prefix-cache-test
python -m scripts.update_readme_results
```

### Retrieval

32 hand-written queries over the 11-document synthetic corpus (`tests/fixtures/retrieval_gold.json`), k = 3.

| Embedder | Mode | Recall@3 | MRR | Recall@3 keyword / paraphrase |
|---|---|---|---|---|
| hashed | bm25 only | 0.906 | 0.866 | 1.000 / 0.625 |
| hashed | dense only | 0.891 | 0.829 | 0.979 / 0.625 |
| hashed | hybrid | 0.906 | 0.863 | 1.000 / 0.625 |

Source: `results/retrieval_eval.json` (commit `5a10005`), produced by `python -m scripts.eval_retrieval`.
`minilm` not in this file: sentence-transformers not installed (pip install -r requirements-optional.txt). `TODO(measure)`: `pip install -r requirements-optional.txt && python -m scripts.eval_retrieval`.

### PII scrubbing

53 test cases (`tests/fixtures/pii_cases.json`), including adversarial ones.

| Category | Cases | PII values | Caught | Missed | Recall | False positives |
|---|---|---|---|---|---|---|
| adversarial | 16 | 17 | 4 | 13 | 0.235 | 1 |
| indian | 10 | 13 | 12 | 1 | 0.923 | 0 |
| negative | 7 | 0 | 0 | 0 | n/a | 1 |
| standard | 20 | 27 | 27 | 0 | 1.000 | 0 |
| **overall** | 53 | 57 | 43 | 14 | 0.754 | 2 |

Source: `results/leakage_eval.json` (commit `5a10005`), produced by `python -m scripts.leakage_eval`. Each missed case is listed in that file and in [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md).

<!-- RESULTS:END -->

**Limitations of these numbers**

- The retrieval corpus has only 11 synthetic documents, so Recall@3 is easy to score well on; treat it as a regression check, not a benchmark. The gold set was written by the author with AI assistance.
- The PII set has 53 hand-written cases. Missed cases (obfuscated emails, names without a title, numbers split across lines, a gate code after "gate access code", a rupee amount, a card number) are listed in [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md).
- No memory or latency figure for a real model is quoted until `scripts/benchmark_real.py` has been run and its JSON committed. Older versions of this README quoted "35 ms TTFT", "~55 tok/s" and "1.8 GB"; those came from `time.sleep()` calls in a fallback and an estimate, not from measurements ([docs/BASELINE.md](docs/BASELINE.md)).
- Prefix caching: earlier text claimed it "cuts prefill latency by over 50%". That was never measured. `benchmark_real.py --prefix-cache-test` measures TTFT with and without KV prefix reuse; the column above shows the result once it has been run.

## Quick start

Linux / macOS:

```bash
git clone https://github.com/shraddhauser/-private-intelligence-rag.git
cd -private-intelligence-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python -m src.cli.main
```

Windows (PowerShell):

```powershell
git clone https://github.com/shraddhauser/-private-intelligence-rag.git
cd -private-intelligence-rag
py -3.11 -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
python -m src.cli.main
```

With no model this runs the mock backend and says so. To use a real model, install `llama-cpp-python`, download `Llama-3.2-3B-Instruct-Q4_K_M.gguf` (about 2 GB, from Hugging Face) into `models/`, then:

```bash
pip install llama-cpp-python
python -m src.cli.main --backend llama --model models/Llama-3.2-3B-Instruct-Q4_K_M.gguf
python -m scripts.benchmark_real --model models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --runs 20 --prefix-cache-test
python -m scripts.update_readme_results
```

Other commands:

```bash
python -m src.cli.benchmark            # pipeline smoke run (prints SIMULATED banner on the mock backend)
python -m scripts.eval_retrieval       # writes results/retrieval_eval.json
python -m scripts.leakage_eval         # writes results/leakage_eval.json
uvicorn src.pcc.server:app --port 8765 # simulated PCC over HTTP
```

Optional: `pip install -r requirements-optional.txt` for the MiniLM embedder, and copy `.env.example` to `.env` to configure a real cloud API (never commit `.env`). The `Makefile` wraps these as `make install | test | lint | run | eval`.

## Running tests

```bash
pytest
```

Expected output: `93 passed, 10 xfailed` in about 2 seconds, with no network, GPU, model weights or API keys. The 10 xfails are adversarial PII cases the scrubber is known to miss; they use `xfail(strict=True)` so the list stays accurate. The suite covers the scrubber and vault (including a hypothesis property test that `restore(scrub(x)) == x`), the PCC leak guard, attestation, DP noise and budget, BM25, routing edge cases, backend selection, the Tier 2 trace and payload, and the measurement scripts. Coverage and a per-file description are in [docs/TESTING.md](docs/TESTING.md).

## Project structure

```
├── config/settings.py          # privacy budget, model ids, EMBEDDER flag
├── data/synthetic_personal_data/  # fictional calendar, notes, notifications
├── src/
│   ├── backend/                # llama.cpp, MLX and mock backends + factory
│   ├── ingestion/              # loaders, hashed + MiniLM embedders, hybrid store
│   ├── privacy/                # PII scrubber, entity vault, differential privacy
│   ├── router/                 # rule-based tier classifier
│   ├── pcc/                    # simulated PCC + attestation, optional real cloud client
│   ├── orchestrator/           # workflow state machine and traces
│   └── cli/                    # interactive CLI and pipeline benchmark
├── scripts/                    # benchmark_real, eval_retrieval, leakage_eval, update_readme_results
├── results/                    # JSON produced by the scripts (quoted in this README)
├── tests/                      # unit/, integration/, adversarial/, fixtures/
└── docs/                       # ARCHITECTURE, DECISIONS, THREAT_MODEL, TESTING, ...
```

## Engineering decisions and trade-offs

- **Hybrid BM25 + dense retrieval**: BM25 for exact names, codes and IDs; the dense side for paraphrases. With the default hashed embedder paraphrase recall is limited; the optional MiniLM embedder addresses that.
- **Reversible tokens instead of deletion**: the cloud answer can still refer to `<PERSON_1>`, and the device turns it back into the real name, so the answer stays useful.
- **4-bit Q4_K_M quantization**: trades a little quality for a model that fits in laptop memory and runs on a CPU.
- **Pluggable backend interface**: llama.cpp, MLX and a clearly labelled mock implement one interface, so the pipeline and tests run anywhere.

Details and the options considered: [docs/DECISIONS.md](docs/DECISIONS.md).

## Limitations and future work

- The scrubber is regex-based: it misses names without a title or lexicon entry, lower-case names, obfuscated emails (`ana [at] example.com`), numbers split across lines or spelled out, and card numbers; it also flags some ordinary words after "code" as secrets. A learned NER model is the obvious next step ([threat model](docs/THREAT_MODEL.md)).
- The router is a handful of regex rules; words like "my" send most personal questions to Tier 1 even when they need heavy reasoning.
- The PCC and its attestation are simulations. Real attestation needs hardware-backed keys and a transparency log.
- DP noise is applied to retrieval scores but the noisy scores are not used downstream, and the budget is per process.
- The real-model benchmark and the MiniLM retrieval numbers still need to be run on a real machine (`TODO(measure)` above).
- MLX backend code is not exercised in CI (needs Apple Silicon).

## Credits, licence, contact

Built by [@shraddhauser](https://github.com/shraddhauser). Model: Meta Llama 3.2 3B Instruct (GGUF quantization by the community; not included in this repo). Embedder: sentence-transformers/all-MiniLM-L6-v2. Licensed under the [MIT License](LICENSE). Changes are listed in [CHANGELOG.md](CHANGELOG.md).
