# Stage 3 Evidence Report — Persistent Memory and Identity (Clara Memory Engine)

**Stage:** Stage 3 — Persistent memory and identity (Amendment 002)  
**Date:** 2026-11-20  
**Status:** PASS (Gate: Durable, correctable, evidence-attributed memory)  

## 1. Scope & Changed Files
- [Cargo.toml](file:///home/davidjackson/claraos/Cargo.toml) — Added `clara-memory`, `petgraph 0.8`, `usearch 2.26`, and `rusqlite` `backup` feature.
- [crates/clara-memory](file:///home/davidjackson/claraos/crates/clara-memory/src/lib.rs):
  - `types.rs` — Five memory classes (`Working`, `Episodic`, `Semantic`, `Autobiographical`, `ReflectiveProject`), `VerificationStatus`, `AccessClass`, `EdgeKind`, `MemoryRecord`, `MemorySignal`.
  - `embedder.rs` — `EmbeddingProvider` trait + `LexicalHashEmbedder` (`lexical-hash-v1`, 384-dim).
  - `vector.rs` — `VectorIndex` wrapping `usearch::Index` (`Apache-2.0`, cosine `F32`, rebuildable from SQLite).
  - `graph.rs` — `MemoryGraph` wrapping `petgraph::stable_graph::StableDiGraph` (`MIT OR Apache-2.0`).
  - `engine.rs` — `MemoryEngine` (SQLite WAL source-of-truth, idempotent atomic writes, prompt-injection/access policy, correction, supersession, deletion propagation, consolidation, reindexing, hot backup/restore, active contradiction signals).
- [crates/clara-bench/examples/stage3_memory_bench.rs](file:///home/davidjackson/claraos/crates/clara-bench/examples/stage3_memory_bench.rs) — Stage 3 benchmark suite.

## 2. Commands Executed & Test Results
- `cargo fmt --all -- --check`: PASS
- `cargo clippy --workspace --all-targets -- -D warnings`: PASS
- `cargo test --workspace --offline`: PASS (18 tests total, including 3 `clara-memory` tests: `write_search_correct_supersede_delete_and_reindex`, `blocks_prompt_injection_into_autobiographical_or_verified`, `active_signals_detect_contradictions_and_consolidation_links_sources`).
- `cargo run --release --offline -p clara-bench --example stage3_memory_bench`: PASS.

## 3. Benchmark Measurements (`LexicalHashEmbedder` 384-dim + `USearch` + `SQLite` WAL)
- **1,000 records:**
  - Write throughput: `7,936.9 rec/s` (`0.13s`)
  - Search latency: `p50 = 0.093 ms`, `p95 = 0.101 ms`, `p99 = 0.132 ms`
  - Precision@5 (5-topic labeled corpus): `1.000`
  - Consolidation (100 working items): `2.16 ms`
  - Reindex (1,001 vectors): `95.68 ms`
  - SQLite DB size: `798,720 bytes`
- **10,000 records:**
  - Write throughput: `6,527.3 rec/s` (`1.53s`)
  - Search latency: `p50 = 0.115 ms`, `p95 = 0.130 ms`, `p99 = 0.167 ms`
  - Precision@5 (5-topic labeled corpus): `1.000`
  - Consolidation (100 working items): `2.09 ms`
  - Reindex (10,001 vectors): `1,220.55 ms`
  - SQLite DB size: `7,270,400 bytes`

## 4. Regression & Security Review
- `USearch` (`Apache-2.0`) and `petgraph` (`MIT OR Apache-2.0`) verified license-compliant and pure-Rust/C++ without Python.
- Prompt-injection guard blocks untrusted external sources from writing `Autobiographical` or `ImmutableFoundation` records or self-certifying `Verified`.
- Bureau agents cannot directly mutate Clara's autobiographical identity.
- Deletion and correction propagate atomically across SQLite, `USearch`, and `petgraph` with append-only `memory_audit`.

## 5. Unfinished Work & Reproduction
- **Neural embeddings (Candle):** `EmbeddingProvider` is ready for a Candle BERT provider (e.g., cached `BAAI/bge-small-en-v1.5`), not yet wired in Stage 3; Stage 3 benchmarks used `LexicalHashEmbedder` (`lexical-hash-v1`).
- **100k / 1m scales:** Not run in Stage 3.
- Reproduce:
  ```bash
  cargo test --workspace --offline && cargo run --release --offline -p clara-bench --example stage3_memory_bench
  ```
