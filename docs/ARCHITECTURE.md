# Architecture

## Flow

```mermaid
flowchart TD
    UserQuery(["User query"]) --> Router{"Tier router<br/>(router/classifier.py, rule-based)"}

    subgraph Device["On the device (one Python process)"]
        subgraph Sources["Synthetic personal data"]
            Cal["calendar.json"]
            Notif["notifications.json"]
            Notes["notes.json"]
        end
        Sources --> Loader["PersonalContextLoader<br/>(ingestion/personal_data.py)"]
        Loader --> Embed["Embedder: hashed random projection (default)<br/>or MiniLM (EMBEDDER=minilm)"]
        Embed --> Store[("LocalHybridVectorStore<br/>dense cosine + BM25")]

        Router -->|"Tier 1"| Retrieve1["Hybrid retrieval, top 2"]
        Store <--> Retrieve1
        Retrieve1 --> DP1["Laplace noise on scores<br/>(epsilon budget accounting)"]
        DP1 --> Backend["Local backend<br/>llama.cpp GGUF / MLX / mock [SIMULATED]"]
        Backend --> Answer1["Local answer"]

        Router -->|"Tier 2"| Retrieve2["Hybrid retrieval, top 2"]
        Store <--> Retrieve2
        Retrieve2 --> DP2["Laplace noise on scores"]
        DP2 --> Scrub["PIIScrubber: query + context to tokens"]
        Scrub <--> Vault[("EphemeralEntityVault<br/>token to raw value, in memory")]
        Restore["Restore tokens in the cloud answer"]
        Vault <--> Restore
        Verify["Check simulated attestation<br/>(nonce, reuse, image hash, HMAC)"]
    end

    subgraph Cloud["Cloud boundary"]
        Guard["Leak guard: reject raw email / phone / SSN"]
        Sim["SimulatedPCCService<br/>templated text, no model [SIMULATED]"]
        Real["OpenAICompatibleCloudService<br/>(optional, real API, no attestation)"]
        Guard --> Sim
        Guard --> Real
    end

    Scrub -->|"tokenised prompt only"| Guard
    Sim -->|"answer + simulated attestation"| Verify
    Real -->|"answer"| Restore
    Verify --> Restore
    Restore --> Answer2["Answer with real names restored"]
    Answer1 --> Out(["Shown to the user"])
    Answer2 --> Out
```

## Tier routing rules

`QueryTierClassifier` counts regex matches in two groups and applies the first rule that fits. This is a rule-based router, not a trained model.

| Personal signals matched | Heavy-reasoning signals matched | Tier | Intent | PII scrubbing | Confidence (fixed) |
|---|---|---|---|---|---|
| ≥ 1 | 0 | 1 (local) | `PERSONAL_CONTEXT_RETRIEVAL` | no | 0.95 |
| 0 | ≥ 1 | 2 (cloud) | `HEAVY_WORLD_KNOWLEDGE` | yes | 0.92 |
| ≥ 1 | ≥ 1 | 2 (cloud) | `HYBRID_COMPLEX_PERSONAL` | yes | 0.88 |
| 0 | 0 | 1 (local, privacy by default) | `LOCAL_ASSISTANT_QUERY` | no | 0.75 |

Signals (case-insensitive):

- **Personal**: pronouns (`my`, `i`, `me`, `we`); `calendar`, `appointment`, `doctor`, `flight`, `gate`, `hotel`, `ticket`; `rent`, `landlord`, `wifi`, `password`, `code`, `deposit`, `bank`, `balance`, `tax`; `note(s)`, `memo`, `notification`, `message(s)`, `remind`, `schedule`; a few names from the synthetic data.
- **Heavy reasoning**: `explain`, `write a program`, `implement`, `algorithm`, `architecture of`; `quantum`, `astronomy`, `calculus`, `proof`, `history of`; `code in`, `python script`, `rust`, `c++`, `compiler`, `distributed consensus`; `deep reasoning`, `complex analysis`, `philosophical`.

The "confidence" values are constants attached to each rule, not probabilities.

## Step trace

Every run records `WorkflowStepTrace` entries (`orchestrator/state.py`):

| Tier | Steps, in order |
|---|---|
| 1 | `ClassifyQuery` → `LocalHybridRetrieval` → `ExecuteLocalSLM` |
| 2 | `ClassifyQuery` → `LocalHybridRetrieval` → `SanitizePII` → `CallPCCEnclave` → `RestoreEntities` |

`tests/integration/test_workflow_trace.py` asserts the Tier 2 order and checks the captured request to the cloud service for raw emails, phones and the queried name.

## Backends

`backend/factory.get_backend()` picks, in order: an explicit `--backend`/`backend=`; the `BACKEND_TYPE` env var; MLX on Apple Silicon if installed; llama.cpp if a GGUF path is given and `llama-cpp-python` is installed; otherwise `MockModelBackend`. It logs the choice, and the mock is labelled `[SIMULATED]` everywhere it appears.

## Hybrid score

`combined = alpha * dense + (1 - alpha) * bm25 / max_bm25`, with `alpha = 0.65` by default and `dense = (cosine + 1) / 2`. `alpha = 1.0` is dense-only and `alpha = 0.0` is BM25-only; `scripts/eval_retrieval.py` reports all three.
