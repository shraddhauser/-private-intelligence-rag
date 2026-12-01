# Baseline: how the app ran before the revamp

Recorded on 2026-11-26, at commit `0240916` (before any revamp change), in a
Linux cloud container with Python 3.13, `pip install -r requirements.txt`,
and **no model weights and no `llama-cpp-python` / `mlx` installed**.

These are the commands that must keep working after every phase.

| Command | What you saw |
|---|---|
| `python -m pytest tests/ -q` | `12 passed` (about 3 s) |
| `python -m src.cli.main` | A Rich banner, "Indexed 11 personal records", a hardware table showing `LlamaModelBackend`, four suggested queries. Typing `1` runs a Tier 1 query; `4` runs a Tier 2 query and shows the entity-vault table; `exit` quits. |
| `python -m src.cli.benchmark` | Four tables: latency (TTFT ≈ 35 ms, ≈ 55.6 tok/s), memory (RSS ≈ 64 MB), PII redaction ("0% (ZERO LEAKAGE)" for 3 sentences), restoration, then "ALL BENCHMARKS PASSED". |

## Why the baseline numbers are not measurements

With no GGUF model loaded, `src/backend/llama_backend.py` (lines 76–86 at
`0240916`) ran a fallback that called `time.sleep(0.035)` before the first
word and `time.sleep(0.018)` between words. The benchmark then reported those
sleeps as "TTFT" and "throughput". The Tier 2 path also hard-coded
`tokens_per_second=65.0` in `src/orchestrator/workflow.py`. The "0% leakage"
column was a constant string, not a computed value. The revamp removes all of
these (see `CHANGELOG.md`).
