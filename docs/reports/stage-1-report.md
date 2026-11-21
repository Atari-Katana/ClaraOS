# Stage 1 Evidence Report — Persistent Cognitive Supervisor

**Stage:** Stage 1 — Persistent Cognitive Supervisor  
**Date:** 2026-11-20  
**Status:** PASS (Gate: Supervisor operates and recovers without a model)  

## 1. Scope & Changed Files
- [Cargo.toml](file:///home/davidjackson/claraos/Cargo.toml) — Added `clara-supervisor` member and `rusqlite` (`0.32`, `bundled`).
- [crates/clara-supervisor](file:///home/davidjackson/claraos/crates/clara-supervisor/src/lib.rs) — Lifecycle state machine (`state.rs`), SQLite WAL durable store (`store.rs`), atomic work/inference quota tracker (`quota.rs`), and async `Supervisor` (`supervisor.rs`).
- [crates/clara-daemon](file:///home/davidjackson/claraos/crates/clara-daemon/src/lib.rs) — Integrated `Supervisor` into `clara-os` daemon without a loaded LLM.
- [crates/clara-bench/benches/stage1_supervisor.rs](file:///home/davidjackson/claraos/crates/clara-bench/benches/stage1_supervisor.rs) — Criterion benchmarks for dispatch, checkpoints, and restart recovery.

## 2. Commands Executed
- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo test --workspace --offline`
- `cargo build --release --offline --bin clara-os`
- Forced termination (`SIGKILL`) + restart recovery smoke test on `target/release/clara-os`
- `cargo bench --bench stage1_supervisor --offline`

## 3. Test Results
- `clara-core`: 7 passed, 0 failed.
- `clara-daemon`: 1 passed, 0 failed.
- `clara-supervisor`: 7 passed, 0 failed:
  - `state::tests::valid_and_invalid_transitions`
  - `quota::tests::quota_enforces_limit_and_releases_on_drop`
  - `supervisor::tests::deduplication_and_priority_ordering`
  - `supervisor::tests::restart_mid_work_recovers_from_checkpoint`
  - `supervisor::tests::emergency_stop_cancels_active_and_persists_across_restart`
  - `supervisor::tests::concurrent_dispatch_respects_quota_without_deadlock`
  - `supervisor::tests::simulated_24h_virtual_clock_operation` *(explicitly identified as a virtual-clock test; actual wall-clock 24h endurance is in Stage 14)*
- Release binary `SIGKILL` + restart recovery: PASS (`clara-os --once` recovered cleanly after `SIGKILL`).

## 4. Benchmark Measurements
- **Hardware / Compiler:** Ryzen 9 5900X, 31 GiB RAM, `rustc 1.94.1`, `SQLite` (bundled via `rusqlite 0.32.1`, WAL mode).
- **Release binary size (`clara-os`):** `3.5M` (includes bundled `libsqlite3`).
- **Idle daemon resources:** `6,184 KiB` RSS, `0.0%` CPU.
- **Criterion (`stage1_supervisor`, 100 samples, 3s warmup):**
  - `stage1_enqueue_claim_complete`: `135.96 µs` (`[135.61 µs, 136.35 µs]`)
  - `stage1_checkpoint_write`: `10.960 µs` (`[10.942 µs, 10.979 µs]`)
  - `stage1_restart_recovery_100_inflight`: `3.2174 ms` (`[3.2104 ms, 3.2255 ms]`)

## 5. Regression & Security Review
- `unsafe_code = "forbid"` remains enforced across all first-party crates.
- Emergency stop persists across restarts in SQLite and blocks non-emergency event submission (`SupervisorError::EmergencyStopped`).
- No Python dependencies or Archive-AI mutations introduced.

## 6. Unfinished Work & Reproduction
- Actual wall-clock 24-hour endurance is deferred to Stage 14 as specified by the Master Plan (virtual-clock 24h test passed in Stage 1).
- Reproduce with:
  ```bash
  cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --offline
  ```
