# Stage 0 Evidence Report — Repository, Architecture, Baselines

**Stage:** Stage 0 — Repository, architecture, baselines  
**Date:** 2026-11-20  
**Status:** PASS (Gate: Reproducible portable Rust foundation)  

## 1. Scope & Changed Files
- [Cargo.toml](file:///home/davidjackson/claraos/Cargo.toml) — Pure-Rust workspace (`clara-core`, `clara-daemon`, `clara-bench`), `unsafe_code = "forbid"`, clippy pedantic lints.
- [deny.toml](file:///home/davidjackson/claraos/deny.toml) — Dependency & license policy.
- [.github/workflows/ci.yml](file:///home/davidjackson/claraos/.github/workflows/ci.yml) — CI pipeline (`check-no-python`, `fmt`, `clippy`, offline `test`, offline `release` build).
- [crates/clara-core](file:///home/davidjackson/claraos/crates/clara-core/src/lib.rs) — Location-agnostic XDG config, `PersonaIdentity`, `ClaraError`, and early UTO temporal primitives.
- [crates/clara-daemon](file:///home/davidjackson/claraos/crates/clara-daemon/src/main.rs) — Minimal event-driven `clara-os` binary with `--check-config`, `--print-paths`, `--once`, and `SIGINT`/`SIGTERM` shutdown.
- [crates/clara-bench](file:///home/davidjackson/claraos/crates/clara-bench/benches/stage0_baseline.rs) — Criterion baseline benchmark harness.
- [docs/architecture.md](file:///home/davidjackson/claraos/docs/architecture.md), [docs/threat-model.md](file:///home/davidjackson/claraos/docs/threat-model.md), [docs/reporting-template.md](file:///home/davidjackson/claraos/docs/reporting-template.md), and ADRs `0001`–`0005` in `docs/adr/`.

## 2. Commands Executed
- `cargo fetch`
- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo test --workspace --offline`
- `/usr/bin/time -p cargo build --release --offline --bin clara-os`
- Three-install-path verification (`plain-install`, `install with spaces`, `install-üñîçødé-日本語`) with `--check-config` and `--once`
- `cargo bench --bench stage0_baseline --offline`

## 3. Test Results
- `clara-core`: 7 passed, 0 failed, 0 ignored (unit + `proptest` + 3-location portable config/dir tests).
- `clara-daemon`: 1 passed, 0 failed, 0 ignored (async start + clean shutdown test).
- `clara-bench`: 0 unit tests (benchmark harness).
- Binary 3-location smoke test (`--check-config` & `--once`): PASS across plain, spaces, and Unicode paths.
- Graceful `SIGTERM` shutdown: exit code `0`.

## 4. Benchmark Measurements
- **Hardware / OS:** AMD Ryzen 9 5900X (24 threads), 31 GiB RAM, NVIDIA GeForce RTX 5060 Ti (16 GiB VRAM), Fedora 44 (`Linux 7.3.3-200.fc44.x86_64`).
- **Compiler:** `rustc 1.94.1 (e408947bf 2026-03-25)`, `cargo 1.94.1`.
- **Clean release build (`clara-os`):** `9.89s` (`real 9.90s`).
- **Incremental release build (`clara-os`):** `2.53s` (`real 2.55s`).
- **Release binary size (`target/release/clara-os`):** `1.5M`.
- **Startup/shutdown (`--once`):** `< 10ms` (`real 0.00s` via `/usr/bin/time -p`).
- **Idle daemon resources (1.5s sample):** `4,188 KiB` RSS, `0.0%` CPU.
- **Criterion (`stage0_baseline`, 100 samples, 3s warmup):**
  - `stage0_paths_resolve`: `936.18 ns` (`[933.58 ns, 939.27 ns]`)
  - `stage0_config_validate`: `4.6789 ns` (`[4.6659 ns, 4.6957 ns]`)
  - `stage0_task_create_validate`: `166.65 ns` (`[166.36 ns, 167.02 ns]`)
  - `stage0_task_json_roundtrip`: `1.7177 µs` (`[1.7146 µs, 1.7212 µs]`)

## 5. Regression & Security Review
- **No-Python check:** `0` Python files in `crates/`, `docs/`, `.github/`; `ldd target/release/clara-os` links only `linux-vdso.so.1`, `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2`.
- **Archive-AI isolation:** `0` code references to Archive-AI; Archive-AI repositories/databases untouched.
- **Safety defaults:** `allow_paid_apis = false` enforced by `ClaraConfig::validate()`; `Ownership::ProtectedUser` mutation by `Clara` or `BureauAgent` rejected by `RecordMeta::check_mutation()`.

## 6. Unfinished Work & Reproduction
- `cargo-audit` and `cargo-deny` binaries are not currently installed on the host `PATH`; `deny.toml` is in place for CI/local runs once installed.
- Reproduce all Stage 0 checks with:
  ```bash
  cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --offline
  ```
