# Clara OS Architecture & Dependency Graph

**Version:** 1.1 (incorporating Amendments 001, 002, 003)  
**Target:** Pure-Rust Linux desktop autonomous cognitive system (`clara-os`)  
**Executive Identity:** Clara Pennington (single persona)

## 1. Crate & Subsystem Dependency Graph

```mermaid
flowchart TD
    UI["clara-ui (Stage 12: Iced / Slint)"] --> DAEMON["clara-daemon (Stage 0-1: Supervisor & Entrypoint)"]
    DAEMON --> CORE["clara-core (Stage 0: Config, Identity, Temporal Primitives)"]
    DAEMON --> INFER["clara-inference (Stage 2: Dreadnought Rust Adapter)"]
    DAEMON --> MEM["clara-memory (Stage 3: SQLite + USearch + petgraph + Candle Embeddings)"]
    DAEMON --> BUREAU["clara-bureau (Stage 5: Native Rust Agent Pool & Policy Engine)"]
    DAEMON --> UTO["clara-uto (Stage 6: Unified Temporal Orchestrator)"]
    DAEMON --> SANDBOX["clara-sandbox (Stage 9: Bubblewrap / seccomp / cgroups v2)"]
    DAEMON --> OBS["clara-observatory (Stage 10: Append-Only Emergence Observatory)"]

    INFER --> DREADNOUGHT["Dreadnought (Mandatory Pure-Rust Inference Engine)"]
    MEM --> CORE
    BUREAU --> CORE
    BUREAU --> INFER
    BUREAU --> SANDBOX
    UTO --> CORE
    UTO --> MEM
    OBS --> CORE
```

## 2. Isolation from Archive-AI

Clara OS is a completely independent project:
- Separate repository (`/home/davidjackson/claraos` or any portable checkout).
- Separate XDG directories (`$XDG_CONFIG_HOME/clara-os`, `$XDG_DATA_HOME/clara-os`, `$XDG_STATE_HOME/clara-os`, `$XDG_CACHE_HOME/clara-os`, or `CLARA_*` overrides).
- Separate databases, inference lifecycle, and daemon process.
- Zero modifications to Archive-AI repositories, databases, or running services.
