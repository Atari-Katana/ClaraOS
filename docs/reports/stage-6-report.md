# Stage 6 Evidence Report — Unified Temporal Orchestrator (UTO)

**Stage:** Stage 6 — Unified Temporal Orchestrator  
**Date:** 2026-11-20  
**Status:** PASS (Gate: User and Clara can reliably create, edit, and coordinate all three scheduling views through the same underlying records)  

## 1. Scope & Changed Files
- [Cargo.toml](file:///home/davidjackson/claraos/Cargo.toml) — Added `clara-uto` and `chrono-tz 0.10`.
- [crates/clara-uto](file:///home/davidjackson/claraos/crates/clara-uto/src/lib.rs):
  - `error.rs` — `UtoError` (Core, Sqlite, InvalidTimezone, DependencyCycle, ProtectedConflict, Validation).
  - `recurrence.rs` — IANA timezone-aware `RecurrencePattern` & `expand_occurrences` (DST spring-forward/fall-back, leap-year Feb 29, cross-midnight durations, exception dates).
  - `store.rs` — `TemporalStore` (SQLite WAL authoritative store for TODOs, Calendar Events, Daily Routines, Dependencies with BFS cycle detection, Reminders with `QuietHours`, ExecutionRecords, hot backup/restore, and append-only `uto_audit_events`).
- [crates/clara-bench/examples/stage6_uto_bench.rs](file:///home/davidjackson/claraos/crates/clara-bench/examples/stage6_uto_bench.rs) — Stage 6 benchmark runner.

## 2. Commands Executed & Test Results
- `cargo fmt --all -- --check`: PASS
- `cargo clippy --workspace --all-targets -- -D warnings`: PASS
- `cargo test --workspace --offline`: PASS (30 tests total, including 3 `clara-uto` tests):
  - `recurrence::tests::handles_dst_spring_forward_and_fall_back`
  - `recurrence::tests::handles_leap_year_and_cross_midnight_and_exceptions`
  - `store::tests::shared_api_links_task_calendar_routine_and_enforces_protected_appointments`
- `cargo run --release --offline -p clara-bench --example stage6_uto_bench`: PASS.

## 3. Benchmark Measurements
- **10,000 tasks create:** `p50 = 26.3 µs`, `p95 = 45.8 µs`
- **10,000 calendar events create:** `0.31s`
- **7-day calendar range query (336 hits):** `0.50 ms`
- **1,000 recurrence definitions x 30 days (30,000 occurrences):** `27,027,708.8 occ/s`
- **SQLite DB size (10k tasks + 10k events + audit):** `25,513,984 bytes`

## 4. Regression & Security Review
- `Ownership::ProtectedUser` appointments cannot be mutated or displaced by Clara (`schedule_clara_event_avoiding_protected` shifts Clara's flexible work instead).
- Optimistic concurrency (`Revision`) rejects stale updates; all writes record append-only `uto_audit_events`.
- Link-not-duplicate enforced via `reserve_task_on_calendar`.

## 5. Unfinished Work & Reproduction
- 100k-task scale benchmark and real 24h/72h/7d wall-clock scheduling endurance were not run in Stage 6 (wall-clock endurance is part of Stage 14).
- Reproduce:
  ```bash
  cargo test --workspace --offline && cargo run --release --offline -p clara-bench --example stage6_uto_bench
  ```
