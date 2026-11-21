# Stage 7 Evidence Report — Autonomous Interest Formation

**Stage:** Stage 7 — Autonomous interest formation  
**Date:** 2026-11-20  
**Status:** PASS (Gate: Sustained self-selected investigations not hardcoded as demonstrations)  

## 1. Scope & Changed Files
- [Cargo.toml](file:///home/davidjackson/claraos/Cargo.toml) — Added `clara-curiosity` member.
- [crates/clara-curiosity](file:///home/davidjackson/claraos/crates/clara-curiosity/src/lib.rs):
  - `types.rs` — `InterestStatus`, `InterestRecord`, `CuriosityPolicy`, `CuriosityMetrics`.
  - `engine.rs` — `CuriosityEngine` (SQLite WAL persistence, `MemoryEngine` gap/contradiction detection, semantic + normalized-title duplicate rejection, safety filtering, cooldown-aware UCB exploration selection, automatic stall abandonment, and longitudinal metrics).

## 2. Commands Executed & Test Results
- `cargo fmt --all -- --check`: PASS
- `cargo clippy --workspace --all-targets -- -D warnings`: PASS
- `cargo test --workspace --offline`: PASS (31 tests total, including `engine::tests::forms_interests_from_gaps_rejects_duplicates_and_abandons_stalled_topics`).

## 3. Regression & Security Review
- Safety filter rejects paid-API/purchase/host-exploit topics (`CuriosityError::Rejected`).
- Cooldown (`revisit_cooldown_secs`), duplicate rejection (`duplicate_similarity_threshold` + normalized title check), and `max_stalls_before_abandon` prevent perpetual self-prompt loops.

## 4. Unfinished Work & Reproduction
- Multi-day wall-clock curiosity endurance is deferred to Stage 14.
- Reproduce:
  ```bash
  cargo test --workspace --offline
  ```
