# Troubleshooting

**The CLI says "Active backend: mock (SIMULATED)".** No model was found. Install `llama-cpp-python` and pass `--backend llama --model path/to/model.gguf` (or set `GGUF_MODEL_PATH`). On Apple Silicon, `pip install mlx mlx-lm` and use `--backend mlx`.

**`pip install llama-cpp-python` fails on Windows.** It compiles C++ code. Install "Desktop development with C++" from the Visual Studio Build Tools, or install a prebuilt CPU wheel: `pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`.

**`ModuleNotFoundError: No module named 'src'`.** Run commands from the repository root with `python -m ...` (for example `python -m src.cli.main`, `python -m scripts.leakage_eval`).

**`EMBEDDER=minilm` raises ImportError.** Run `pip install -r requirements-optional.txt`. The first run downloads the model (about 90 MB) from Hugging Face.

**`--cloud openai` raises "CLOUD_API_KEY is not set".** Copy `.env.example` to `.env`, fill in the key, and export the variables (or set them in your shell). For Gemini set `CLOUD_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai` and `CLOUD_MODEL=gemini-2.0-flash`.

**"SECURITY VIOLATION: Raw unmasked PII detected".** The scrubber missed something and the leak guard stopped the request. This is the intended behaviour; see `docs/THREAT_MODEL.md`.

**`test_readme_results_block_is_up_to_date` fails.** A file in `results/` changed. Run `python -m scripts.update_readme_results` and commit the README.

**Benchmark numbers look very different from someone else's.** They depend on CPU, thread count, RAM speed and whether layers are offloaded to a GPU. Every `results/benchmark_*.json` records the hardware it ran on.
