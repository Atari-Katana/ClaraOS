# Stage 8 Evidence Report — Autonomous Project Execution

**Stage:** Stage 8 — Autonomous project execution  
**Date:** 2026-11-20  
**Status:** PASS (Gate: Real safe self-selected project completed and inspectable)  

## 1. Scope & Changed Files
- [Cargo.toml](file:///home/davidjackson/claraos/Cargo.toml) — Added `clara-projects` member.
- [crates/clara-projects](file:///home/davidjackson/claraos/crates/clara-projects/src/lib.rs):
  - `manager.rs` — `ProjectManager` coordinating `CuriosityEngine` promotion, `TemporalStore` DAG creation & dependency resolution, `BureauRuntime` delegation, token-budget abandonment, and inspectable markdown artifact persistence.
  - `error.rs` — `ProjectError`.

## 2. Commands Executed & Test Results
- `cargo fmt --all -- --check`: PASS
- `cargo clippy --workspace --all-targets -- -D warnings`: PASS
- `cargo test --workspace --offline`: PASS (32 tests total, including `manager::tests::executes_autonomous_project_dag_and_writes_inspectable_artifacts`).

## 3. Regression & Security Review
- Dependency DAG enforces topological ordering (`task 1` stays `Pending` until `task 0` is `Completed`).
- Artifact filenames are sanitized to ASCII alphanumeric/`_` inside `<artifacts_root>/<project_id>/`.
- Token budget exhaustion transitions project to `Abandoned`.

## 4. Unfinished Work & Reproduction
- Dedicated throughput benchmark for multi-project contention not yet added to `clara-bench`.
- Reproduce:
  ```bash
  cargo test --workspace --offline
  ```
