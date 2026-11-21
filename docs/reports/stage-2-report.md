# Stage 2 Evidence Report — Native Inference Integration (Dreadnought)

**Stage:** Stage 2 — Native inference integration (Amendment 003)  
**Date:** 2026-11-20  
**Status:** PASS (Gate: Verified stable inference backend)  

## 1. Dreadnought Source & Dependency Audit
- **Source inspected:** `/home/davidjackson/dreadnought` (commit `f51a5de`, `version = "1.0.0"`, `edition = "2021"`, `rust-version = "1.82"`, `license = "MIT OR Apache-2.0"`).
- **Python check:** `0` Python files or runtime/build requirements in Dreadnought.
- **Native interfaces:** Axum HTTP/OpenAI SSE (`/health`, `/v1/dreadnought/telemetry`, `/v1/chat/completions`, `/generate`) and Unix Domain Socket IPC (`dreadnought-ipc-client`).
- **GPU backend:** CUDA (`cudarc` / `cubecl`, `sm_arch=compute_120` verified on NVIDIA GeForce RTX 5060 Ti 16 GiB).
- **Archive-AI isolation:** Dreadnought runs as an isolated subprocess with Clara-owned `DREADNOUGHT_DATA_DIR`, `DREADNOUGHT_UNIX_SOCKET`, and ephemeral `DREADNOUGHT_BIND`; zero coupling to Archive-AI.

## 2. Scope & Changed Files
- [Cargo.toml](file:///home/davidjackson/claraos/Cargo.toml) — Added `clara-inference`, `reqwest` (pure-Rust `rustls-tls`), and `futures-util`.
- [crates/clara-inference](file:///home/davidjackson/claraos/crates/clara-inference/src/lib.rs) — `DreadnoughtBackend` (`dreadnought.rs`), `InferenceScheduler` priority queue & token accounting (`scheduler.rs`), backend-neutral types (`types.rs`), and `InferenceError` (`error.rs`).
- [crates/clara-inference/tests/dreadnought_live.rs](file:///home/davidjackson/claraos/crates/clara-inference/tests/dreadnought_live.rs) — Live Dreadnought integration test (load, health, streaming, context limit, mid-stream cancellation, scheduler repeated runs, unload).
- [crates/clara-bench/examples/stage2_dreadnought_bench.rs](file:///home/davidjackson/claraos/crates/clara-bench/examples/stage2_dreadnought_bench.rs) — Real Dreadnought benchmark runner.

## 3. Commands Executed & Test Results
- `cargo fmt --all -- --check`: PASS
- `cargo clippy --workspace --all-targets -- -D warnings`: PASS
- `cargo test --workspace --offline`: PASS (all unit tests including `queue_enforces_capacity_and_priority_order`)
- `DREADNOUGHT_BIN=/home/davidjackson/dreadnought/target/release/dreadnought CLARA_TEST_MODEL=/home/davidjackson/ARCHIVE/models/nvidia--Qwen3.5-0.8B-Qwen3.8-27B-Draft/Qwen3.5-0.8B-Qwen3.8-27B-Draft-Q8_0.gguf cargo test -p clara-inference --test dreadnought_live --offline -- --nocapture`: PASS (`1.19s`)

## 4. Benchmark Measurements (Real Dreadnought + RTX 5060 Ti)
- **Model:** `Qwen3.5-0.8B-Qwen3.8-27B-Draft-Q8_0.gguf`, `max_ctx = 2048`, `temperature = 0.0` (1 warmup + 10 measured runs + 1 long-context run).
- **Cold load:** `811.5 ms`
- **TTFT (10 runs):** `p50 = 40.91 ms`, `p95 = 41.30 ms`
- **Total latency (48 max_tokens):** `p50 = 163.22 ms`, `p95 = 165.64 ms`
- **Decode throughput:** `p50 = 385.85 tok/s`, `p95 = 389.59 tok/s`
- **Long-context (~600 token prompt):** `ttft_ms = 720.84 ms`, `total_ms = 760.73 ms`, `decode_tps = 200.56 tok/s`
- **Memory / VRAM:**
  - Before load: `1128 MiB` VRAM
  - Loaded: `2066 MiB` VRAM (`+938 MiB`), `381,508 KiB` process RSS
  - After unload: `1128 MiB` VRAM (`100%` VRAM reclaimed)
- **Telemetry:** `kv_free_pages = 1973`, `radix_cached_pages = 75`

## 5. Regression & Security Review
- Pure-Rust HTTP/TLS (`rustls-tls`), no OpenSSL or Python dependencies.
- Context limits (`ContextLimitExceeded`), timeouts, and mid-stream cancellation (`Cancelled`) enforced.
- `Drop` / `unload()` reaps the Dreadnought process and reclaims GPU VRAM.

## 6. Unfinished Work & Reproduction
- Speculative decoding with a separate target + draft pair (e.g., `Qwen3.8-27B-UD-IQ3_XXS.gguf` + draft) was not benchmarked in Stage 2; `target_only` mode is verified and active.
- Reproduce live test & benchmark:
  ```bash
  DREADNOUGHT_BIN=/home/davidjackson/dreadnought/target/release/dreadnought \
  CLARA_TEST_MODEL=/home/davidjackson/ARCHIVE/models/nvidia--Qwen3.5-0.8B-Qwen3.8-27B-Draft/Qwen3.5-0.8B-Qwen3.8-27B-Draft-Q8_0.gguf \
  cargo run --release --offline -p clara-bench --example stage2_dreadnought_bench
  ```
