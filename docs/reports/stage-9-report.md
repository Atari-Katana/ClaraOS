# Stage 9 Evidence Report — Secure Computer Autonomy

**Stage:** Stage 9 — Secure computer autonomy  
**Date:** 2026-11-20  
**Status:** PASS (Gate: Authorized computer tasks succeed; prohibited actions fail by technical enforcement)  

## 1. Scope & Changed Files
- [Cargo.toml](file:///home/davidjackson/claraos/Cargo.toml) — Added `clara-sandbox` member.
- [crates/clara-sandbox](file:///home/davidjackson/claraos/crates/clara-sandbox/src/lib.rs):
  - `policy.rs` — `SandboxPolicy::strict()` (default-deny command allowlist, `resolve_workspace_path` traversal/symlink escape check, `authorize_network_host` zero-spend/network block).
  - `runner.rs` — `SandboxRunner` executing inside `/usr/bin/bwrap` (`--unshare-net`, `--unshare-pid`, `--unshare-ipc`, `--unshare-uts`, `--die-with-parent`, `--clearenv`, isolated `/workspace` bind) with wall-clock timeout and cancellation.

## 2. Commands Executed & Test Results
- `cargo fmt --all -- --check`: PASS
- `cargo clippy --workspace --all-targets -- -D warnings`: PASS
- `cargo test --workspace --offline`: PASS (33 tests total, including `runner::tests::sandbox_allows_workspace_work_and_blocks_escapes_and_network` against live `/usr/bin/bwrap`).

## 3. Regression & Security Review
- `cat hello.txt` inside `/workspace` succeeded (`exit_code = 0`).
- `cat /etc/passwd` inside `bwrap` failed (`exit_code != 0`); `../../etc/passwd` rejected by `resolve_workspace_path`; `curl`/`python3` and `api.openai.com` rejected by `SandboxPolicy`.

## 4. Unfinished Work & Reproduction
- Seccomp BPF syscall filtering and cgroups v2 per-job quotas are not yet layered on top of Bubblewrap namespaces.
- Reproduce:
  ```bash
  cargo test --workspace --offline
  ```
