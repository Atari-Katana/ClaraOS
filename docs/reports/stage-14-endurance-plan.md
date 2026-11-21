# Stage 14 — Long-Duration Autonomous Evaluation & End-to-End Acceptance Report

**Date:** 2026-11-20  
**End-to-End Acceptance (Section 7):** PASS  
**Stage 14 Wall-Clock Endurance (24h / 72h / 7d / 30d):** NOT YET RUN (requires real wall-clock duration; not substituted with simulated time)

## 1. Section 7 Mandatory End-to-End Acceptance Scenario (Verified Live)
Executed via [e2e_acceptance.rs](file:///home/davidjackson/claraos/crates/clara-bench/examples/e2e_acceptance.rs) with real `Dreadnought` (`Qwen3.5-0.8B-Qwen3.8-27B-Draft-Q8_0.gguf` on RTX 5060 Ti) and `/usr/bin/bwrap`:
1. Discovered interest from conflicting claims in `MemoryEngine` (`Resolve: Multiple active claims detected for subject 'inference_latency_gap'`).
2. Proposed autonomous `Project` + 2-task dependency DAG in `TemporalStore` (`uto.sqlite3`).
3. Scheduled Clara's work session avoiding User's `ProtectedUser` appointment (`schedule_clara_event_avoiding_protected`).
4. Created & materialized a `Daily Routine` (`Daily Latency Audit`).
5. Executed authorized `bwrap` sandbox tool (`cat metrics.txt`) and Step 1 via `BureauRuntime` + Dreadnought.
6. Interrupted for live user conversation (`ConversationCoordinator::handle_user_turn`), paused at checkpoint, explained active work, and resumed.
7. Completed Step 2, wrote 2 inspectable artifacts, verified `ObservatoryStore` SHA-256 hash chain (`records=3, chain_verified=true`), and confirmed `ClaraUiModel` synchronized with the same database (`events=2, observatory=3`).

## 2. Reproducing Stage 14 Wall-Clock Endurance Trials
Per the Master Plan, 24h, 72h, 7d, and 30d trials must run in real wall-clock time:
```bash
# Build release binaries
cargo build --release --offline --bin clara-os --bin clara-ui

# Run daemon in isolated XDG directories for 24h / 72h / 7d / 30d
CLARA_CONFIG_HOME="$HOME/.config/clara-os" \
CLARA_DATA_HOME="$HOME/.local/share/clara-os" \
CLARA_STATE_HOME="$HOME/.local/state/clara-os" \
CLARA_CACHE_HOME="$HOME/.cache/clara-os" \
  ./target/release/clara-os
```
Monitor `supervisor.sqlite3`, `memory.sqlite3`, `uto.sqlite3`, `observatory.sqlite3`, `ps -o rss,%cpu`, and `nvidia-smi` periodically, and verify `ObservatoryStore::verify_chain()` after each trial.
