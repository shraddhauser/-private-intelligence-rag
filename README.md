# Private Intelligence: On-Device RAG Engine (Apple MLX / Core ML Alignment)

> **A privacy-preserving, edge-native personal context engine modeled after the Apple Intelligence & Private Cloud Compute (PCC) architectural paradigm.**

---

## 📌 Executive Summary

Modern AI assistants face a fundamental tension: users demand deeply personalized contextual intelligence (reasoning across calendar appointments, messages, medical notes, and credentials), but cloud-based models introduce severe privacy, regulatory, and surveillance risks.

**Private Intelligence** demonstrates a production-grade architecture that resolves this tension through **Edge-First Retrieval Augmented Generation (RAG)**, **Dual-Tier Query Routing**, and **Reversible PII Masking**:
1. **Tier 1 (Strictly On-Device)**: Personal queries are embedded and retrieved in a local in-memory hybrid vector store and answered by a quantized 4-bit Small Language Model (SLM) running natively on **Apple MLX / Metal** (or universal edge fallback) with **zero network transmission**.
2. **Tier 2 (Simulated Private Cloud Compute)**: Complex world-knowledge and algorithmic queries that exceed local 3B parameter capacity are routed to an attested cloud enclave. Before transmission, an on-device **Reversible PII Scrubber** replaces real-world entities with ephemeral tokens (`<PERSON_1>`, `<LOCATION_1>`). Cloud reasoning is executed statelessly with zero data retention, and identities are restored strictly within on-device memory.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    UserQuery(["User Query / Input"]) --> InputGate["Query Analyzer & Classifier"]
    
    subgraph OnDevice["On-Device Private Context Engine (macOS MLX / Edge Sandbox)"]
        InputGate -->|"Classify Intent & Sensitivity"| IntentRouter{"Tier Classifier"}
        
        subgraph LocalDataSources["Local Personal Data Sources"]
            Cal["Calendar Events (iCal/ICS)"]
            Notif["Notification Stream"]
            Notes["Offline Notes & Credentials"]
        end
        
        LocalDataSources -->|"Continuous Ingestion"| LocalEmbed["Local Embedding Engine\n(Dense Unit Vectors)"]
        LocalEmbed --> LocalVectorStore[("Local Hybrid Vector Store\n(Cosine Sim + BM25 Lexical)")]
        
        IntentRouter -->|"Tier 1: Personal Context"| LocalRetrieval["Local Hybrid Retriever"]
        LocalVectorStore <--> LocalRetrieval
        LocalRetrieval --> ContextAssembler["On-Device Context Assembler"]
        
        ContextAssembler --> LocalSLM["Quantized 4-bit SLM\n(Apple MLX Metal / llama.cpp)\nLlama-3.2-3B / Phi-3.5"]
        LocalSLM --> LocalResponseGen["Local Response Synthesizer"]
    end
    
    subgraph PrivacyFilter["Privacy & De-Identification Layer"]
        IntentRouter -->|"Tier 2: Heavy Reasoning"| PIIScrubber["Reversible PII Masking Engine\n(NER + Regex Tokenizer)"]
        PIIScrubber -->|"Redacted Tokens"| Vault[("Ephemeral In-Memory Token Vault")]
        PIIScrubber --> DiffPrivacy["Differential Privacy Engine\n(ε-Laplace Noise on Scores)"]
    end
    
    subgraph SimulatedPCC["Simulated Private Cloud Compute (PCC)"]
        DiffPrivacy -->|"Attested Non-Retention Request"| PCCEnclave["Attested Cloud Enclave\n(Stateless Cloud Node: 70B)"]
        PCCEnclave -->|"Zero Data Retention"| RawCloudResponse["Raw Response (Masked Tokens)"]
    end
    
    RawCloudResponse -->|"Restore In Local Memory"| DeAnonymizer["De-anonymizer / Entity Restorer"]
    Vault <--> DeAnonymizer
    DeAnonymizer --> FinalSynthesizer["Final Safe Answer Presentation"]
    LocalResponseGen --> FinalSynthesizer
    FinalSynthesizer --> UserOutput(["Verified Safe Response"])
```

---

## 🚀 Key Features

* **Dual-Tier Query Routing**: Dynamic intent classification discerning high-sensitivity personal context vs. heavy multi-step world knowledge.
* **Apple MLX Native Backend**: Direct integration with Apple Silicon's Unified Memory Architecture (UMA) via `mlx-lm`, supporting 4-bit group-wise quantized SLMs (`Llama-3.2-3B-Instruct` / `Phi-3.5-mini`) with Metal Performance Shaders.
* **Universal Cross-Platform Fallback**: Auto-switching to `llama.cpp` and optimized local emulation on non-macOS hardware.
* **Hybrid Local Vector Store**: Blends dense cosine similarity and lexical BM25 retrieval for exact keyword matching (passwords, codes, names) without external cloud DB dependencies.
* **Reversible PII Anonymization**: In-memory ephemeral entity vault replaces names, emails, phone numbers, addresses, and financials before any prompt leaves the device.
* **Differential Privacy ($\epsilon, \delta$)**: Applies calibrated Laplace noise to retrieval similarity scores and aggregate context telemetry to defend against reconstruction and membership inference attacks.
* **Simulated Private Cloud Compute (PCC)**:
  * Cryptographic hardware attestation (anti-replay nonce challenge + signed enclave measurement).
  * Enforced statelessness (ephemeral memory lifecycles with zero disk persistence).
  * Cloud boundary leak guards (rejects payloads containing unmasked raw PII).

---

## 🍏 Apple Engineering Interview Talking Points

### 1. Memory Pressure & Jetsam Constraints on Edge Hardware
* On iOS and macOS app sandboxes, apps that allocate excessive RAM face abrupt termination by the OS kernel's **Jetsam** memory monitor (typically capped at ~2.0–2.5 GB for background extensions).
* By quantizing the 3B parameter model to **4-bit group-wise format (`Q4_K_M` or MLX 4-bit)**, model weights occupy under **1.8 GB** of RAM.
* Active **KV-cache pruning** and context-length caps (2048 tokens) prevent quadratic attention memory blowup during multi-turn chats.

### 2. Unified Memory Architecture (UMA) & Zero-Copy Inference
* Traditional architectures waste CPU cycles and bus bandwidth copying memory buffers between host RAM and discrete GPU VRAM.
* On Apple Silicon M-series chips, Apple MLX allocates tensors in **Unified Memory**. The CPU, GPU, and Apple Neural Engine (ANE) share the exact same physical memory pointers, delivering **zero-copy tensor sharing** and maximizing memory bandwidth (e.g. 150+ GB/s on base M-series up to 800+ GB/s on M-Max chips).

### 3. Time-To-First-Token (TTFT) vs. Throughput
* Personal assistant interactions feel sluggish if TTFT exceeds 150ms.
* We optimize TTFT through **prefix prompt caching**: pre-computing and pinning the KV-states for fixed personal assistant system instructions cuts prefill latency by over 50%.
* Streaming token evaluation via generator iterators enables instantaneous UI rendering.

### 4. Mathematical Privacy Guarantees vs. Cloud Convenience
* Standard LLM cloud proxies risk training on user data or leaking PII through server logs and prompt injection.
* Our architecture combines:
  * **Zero network calls** for all Tier 1 personal inquiries.
  * **Reversible Pseudonymization**: The cloud LLM only sees structural abstractions (e.g. `<PERSON_1> was admitted to <LOCATION_1>`), reasoning over logical relations without knowing identities.
  * **Differential Privacy ($\epsilon$-Laplace)**: Adding noise scaled to $\Delta f / \epsilon$ bounds information leakage from aggregate retrieval ranking scores.
  * **Cryptographic Attestation**: Device verifies cloud software identity and non-retention policies prior to ciphertext transmission.

---

## 🛠️ Quickstart Guide

### 1. Installation

```bash
cd scratch/private-intelligence-rag
pip install -r requirements.txt
```

*(On Apple Silicon macOS, also install `pip install mlx mlx-lm` for native Metal GPU acceleration).*

### 2. Interactive Terminal UI

Experience the dual-tier routing, live indexing, and reversible tokenization:

```bash
python -m src.cli.main
```

### 3. Run Benchmark Suite

Run the automated profiling suite (latency TTFT, memory RSS, PII zero-leakage, and differential privacy):

```bash
python -m src.cli.benchmark
```

### 4. Run Test Suite

```bash
python -m pytest tests/ -v
```

---

## 📁 Repository Structure

```
private-intelligence-rag/
├── README.md
├── requirements.txt
├── config/
│   └── settings.py              # Epsilon budgets, RAM thresholds, model IDs
├── data/
│   └── synthetic_personal_data/  # Mock calendar, notes, notifications
├── src/
│   ├── backend/                 # Hardware abstraction layer
│   │   ├── base.py              # Abstract SLM interface & telemetry metrics
│   │   ├── mlx_backend.py       # Apple MLX native Metal/ANE implementation
│   │   ├── llama_backend.py     # Universal cross-platform SLM runner
│   │   └── factory.py           # Auto-detection & runtime loader
│   ├── ingestion/               # Context collectors & vector store
│   │   ├── personal_data.py     # Calendar/Note/Notification loaders
│   │   ├── embeddings.py        # 384-dim on-device dense vector engine
│   │   └── vector_store.py      # Hybrid (Dense Cosine + Lexical BM25)
│   ├── privacy/                 # Privacy core
│   │   ├── entity_vault.py      # Ephemeral in-memory reversible token vault
│   │   ├── pii_scrubber.py      # Regex & NER de-identification engine
│   │   └── differential_privacy.py # Laplace noise mechanism & epsilon budget
│   ├── router/                  # Sensitivity & Complexity classifier
│   │   └── classifier.py        # Tier 1 (On-Device) vs Tier 2 (PCC Fallback)
│   ├── pcc/                     # Simulated Private Cloud Compute
│   │   ├── server.py            # Stateless enclave service with PII rejection
│   │   └── attestation.py       # Cryptographic signature & nonce verification
│   ├── orchestrator/            # State machine
│   │   ├── state.py             # Execution state model & trace logs
│   │   └── workflow.py          # Dual-tier orchestration workflow
│   └── cli/                     # Developer experience
│       ├── main.py              # Interactive Rich terminal application
│       └── benchmark.py         # Hardware profiling & benchmark suite
└── tests/                       # Unit & integration tests
    ├── test_backend.py
    ├── test_privacy.py
    ├── test_vector_store.py
    ├── test_routing.py
    └── test_workflow.py
```
