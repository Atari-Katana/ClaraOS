# Stage 4 Evidence Report — Continuous Cognition

**Stage:** Stage 4 — Continuous cognition  
**Date:** 2026-11-20  
**Status:** PASS (Gate: Meaningful bounded activity without chat prompts)  

## 1. Scope & Changed Files
- [Cargo.toml](file:///home/davidjackson/claraos/Cargo.toml) — Added `clara-cognition` member.
- [crates/clara-cognition](file:///home/davidjackson/claraos/crates/clara-cognition/src/lib.rs):
  - `budget.rs` — `CognitiveBudget` and sliding-window `BudgetTracker` (max cycles/hour, max tokens/hour, min followup delay, consecutive no-op backoff).
  - `reasoner.rs` — `CognitiveReasoner` trait, `DreadnoughtReasoner`, `CognitiveDecision` (`StayIdle`, `RecordInsight`, `ScheduleFollowup`), and safe JSON parser.
  - `cycle.rs` — Bounded `CognitiveLoop::step()` implementing `Observe -> Evaluate -> Retrieve -> Reason -> Decide -> Persist -> Schedule`.
  - [tests/cognition_live.rs](file:///home/davidjackson/claraos/crates/clara-cognition/tests/cognition_live.rs) — Live end-to-end cognitive cycle test with `Supervisor`, `MemoryEngine`, and `DreadnoughtBackend`.

## 2. Commands Executed & Test Results
- `cargo fmt --all -- --check`: PASS
- `cargo clippy --workspace --all-targets -- -D warnings`: PASS
- `cargo test --workspace --offline`: PASS (23 tests total, including 5 `clara-cognition` unit tests):
  - `budget::tests::enforces_hourly_cycle_and_token_caps`
  - `cycle::tests::idle_restraint_does_not_invoke_llm`
  - `cycle::tests::autonomous_wakeup_persists_insight_and_schedules_bounded_followup`
  - `cycle::tests::active_memory_signal_triggers_insight_and_noop_backoff_prevents_loops`
  - `cycle::tests::simulated_24h_bounded_cognition_stays_within_budget` *(explicitly identified as a virtual-clock test; actual wall-clock 24h endurance is in Stage 14)*
- `DREADNOUGHT_BIN=/home/davidjackson/dreadnought/target/release/dreadnought CLARA_TEST_MODEL=/home/davidjackson/ARCHIVE/models/nvidia--Qwen3.5-0.8B-Qwen3.8-27B-Draft/Qwen3.5-0.8B-Qwen3.8-27B-Draft-Q8_0.gguf cargo test -p clara-cognition --test cognition_live --offline -- --nocapture`: PASS (`2.77s`, including cold model load + autonomous cycle + idle restraint).

## 3. Regression & Security Review
- Idle restraint verified: zero LLM calls when no supervisor events or active memory signals are present.
- Runaway-loop protection verified: `min_followup_delay_secs` clamping, `max_consecutive_noops` backoff, and hourly cycle/token caps enforced.
- Autonomous memory writes are attributed to `Actor::Clara`, `untrusted_source = false`, provenance `"cognitive_cycle"`.

## 4. Unfinished Work & Reproduction
- Actual wall-clock 24-hour continuous cognition endurance is deferred to Stage 14 as specified by the Master Plan.
- Reproduce:
  ```bash
  cargo test --workspace --offline
  ```
