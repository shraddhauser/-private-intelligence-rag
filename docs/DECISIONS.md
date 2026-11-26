# Decision records

Each record states a decision that is reflected in the code. Where the reasoning comes from the revamp plan rather than a note written at the time, it says so.
<!-- TODO(Shraddha): confirm or correct the "Why" lines from your own memory of building it. -->

## ADR-001: Hybrid BM25 + dense retrieval

- Context: personal questions mix exact identifiers ("UA842", "gate code", a person's name) with loosely worded requests ("did the airline move me to a better cabin?").
- Options considered: BM25 only; dense embeddings only; a weighted blend of both.
- Decision: blend them in `LocalHybridVectorStore.search` (`alpha = 0.65` on the dense side).
- Why: BM25 keeps exact names, codes and IDs from being lost; a dense score can match paraphrases.
- Trade-off accepted: two indexes to keep in memory, and a weight that has to be tuned. With the default hashed embedder the dense side is lexical, so on the current gold set hybrid does not beat BM25 (see `results/retrieval_eval.json`); the MiniLM option exists to test whether a learned embedder changes that.

## ADR-002: Reversible tokens rather than deleting PII

- Context: Tier 2 sends text to a cloud model that must not see personal details, but the answer must still be about the right people and places.
- Options considered: delete PII; replace it with generic labels ("[NAME]"); replace it with numbered tokens kept in a local map.
- Decision: numbered tokens (`<PERSON_1>`, `<EMAIL_2>`) in an in-memory `EphemeralEntityVault`, restored on the device and cleared after each request.
- Why: the cloud answer stays useful; it can say "remind `<PERSON_1>`" and the device turns that back into the name. Numbering keeps two different people distinct.
- Trade-off accepted: the cloud still sees structure (how many people, which roles), and anything the regex scrubber misses goes out in clear text (see `THREAT_MODEL.md`).

## ADR-003: 4-bit Q4_K_M quantization for the local model

- Context: the local model has to run on an ordinary laptop CPU with limited RAM.
- Options considered: FP16 3B (about 6 GB of weights); 8-bit; 4-bit Q4_K_M; a smaller 1B model.
- Decision: a published 4-bit Q4_K_M GGUF of Llama 3.2 3B Instruct (about 2 GB file). The quantization was done by the model publisher, not in this project.
- Why: roughly a quarter of FP16 memory with a modest quality loss, and llama.cpp runs it on CPU on Windows, Linux and macOS.
- Trade-off accepted: some loss of answer quality. Memory and speed are only claimed once `scripts/benchmark_real.py` has measured them.

## ADR-004: Pluggable backend interface (MLX / llama.cpp / mock)

- Context: the pipeline should run on Apple Silicon, on other laptops, and in CI with no model at all.
- Options considered: hard-code llama.cpp; hard-code MLX; an abstract backend with several implementations.
- Decision: `BaseModelBackend` with `MLXModelBackend`, `LlamaModelBackend` and `MockModelBackend`, chosen by `get_backend()`.
- Why: one code path for routing, retrieval and privacy; tests run in about two seconds offline.
- Trade-off accepted: the mock must be labelled everywhere so its output is never mistaken for a model's. Before the revamp the fallback lived inside the llama backend and its `sleep()` timings were reported as measurements; it is now a separate class that sets `simulated=True` and starts every answer with `[SIMULATED]`.

## ADR-005: Simulate the private cloud, keep a real-API option

- Context: Apple Private Cloud Compute cannot be called from this project, but the boundary checks (leak guard, attestation) are part of the design.
- Options considered: call a real cloud model only; simulate everything; simulate by default with an optional real API behind the same interface.
- Decision: `SimulatedPCCService` by default; `OpenAICompatibleCloudService` when `CLOUD_BACKEND=openai`.
- Why: the demo and tests need no keys or network; the real client proves the interface works with an actual model.
- Trade-off accepted: the simulated attestation uses a shared HMAC key and proves nothing about hardware; a real API returns no attestation at all, and the workflow reports `attestation_verified = False` for it.
