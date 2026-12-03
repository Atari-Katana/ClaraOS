# Clara OS

**Clara OS** is a local-first, persistent autonomous cognitive system and desktop companion written in pure Rust. It is built around the **Clara Pennington** persona and uses a local **llama.cpp** (`llama-server`) inference engine.

## Workspace Architecture

Clara OS is organized as a Cargo workspace under `crates/`:

| Crate | Purpose |
|---|---|
| `clara-core` | XDG path resolution, TOML configuration (`ClaraConfig`, `PersonaConfig`), and temporal records |
| `clara-autotuner` | Multi-objective autotuning for tunable settings across Clara OS |
| `clara-governor` | Autonomy policy boundary, persisted approvals, budgets, and evidence verification |
| `clara-supervisor` | Lifecycle state machine, resource quotas, checkpoints, and persistent emergency stop |
| `clara-inference` | llama-server HTTP/SSE client, managed process lifecycle, and priority `InferenceScheduler` |
| `clara-memory` | SQLite + `usearch` vector memory engine with verification and audit history |
| `clara-cognition` | Bounded autonomous cognitive loop (`CognitiveLoop`, `InferReasoner`, hourly token/cycle budgets) |
| `clara-bureau` | Policy-enforced subagent delegation and crash recovery |
| `clara-uto` | Unified Temporal Orchestrator for TODOs, calendar events, and daily routines |
| `clara-curiosity` | Interest discovery and exploration tracking |
| `clara-projects` | Multi-step project and artifact management |
| `clara-sandbox` | Sandboxed command runner |
| `clara-observatory` | SHA-256 hash-chained audit store and longitudinal summaries |
| `clara-conversation` | Session coordination and quiet-hours-aware notifications |
| `clara-voice` | Clause chunking and barge-in-capable voice turn pipeline |
| `clara-diagnostics` | Self-diagnostics, verification harness, and bounded repair engine (`clara-doctor`) |
| `clara-runtime` | Unified runtime, namespace lock, shared scheduler, and UDS IPC |
| `clara-daemon` | Headless supervisor daemon binary (`clara-os`) |
| `clara-gpui` | Native Linux GPUI desktop prototype (`clara-gpui`) with live llama-server streaming, Preferences panel, and Reasoning Effort selector |

## Prerequisites

- **Rust (stable >= 1.82)** for all core crates and the `clara-os` daemon
- **Rust `nightly` toolchain** for `clara-gpui` (`gpui-pre = 0.3.12`)
- **llama-server** inference binary (e.g. `LLAMA_SERVER_BIN=/path/to/llama-server`) and a local GGUF model
- **Linux desktop** (Wayland or X11) for the GUI application

## Building

Use the root rebuild script to compile both the stable workspace and the nightly `clara-gpui` binary, then run headless verification checks:

```bash
./rebuild.sh           # Release build (offline) + headless checks
./rebuild.sh --clean   # Clean build artifacts first, then rebuild
./rebuild.sh --check   # Also run rustfmt check and workspace clippy (-D warnings)
./rebuild.sh --test    # Also run stable + clara-gpui unit tests
./rebuild.sh --debug   # Build debug profile instead of release
./rebuild.sh --online  # Allow Cargo network access
```

## Running

### GPUI Desktop Prototype

```bash
./launch-gpui.sh
```

Useful flags:

```bash
./launch-gpui.sh --check-only   # Verify binary, config, and headless check
./launch-gpui.sh --rebuild      # Rebuild clara-gpui before launching
./launch-gpui.sh --wayland      # Force Wayland backend
./launch-gpui.sh --x11          # Force X11 / XWayland backend
```

`launch-gpui.sh` connects to an existing llama-server at `LLAMA_SERVER_URL` (or `LLAMA_BIND`, default `127.0.0.1:8080`) or starts llama-server automatically using the model settings in `clara.toml`.

### Daemon

```bash
./launch.sh
```

`launch.sh` runs preflight checks, starts llama-server if no healthy server is already available, starts the `clara-os` daemon in the background, and then launches `clara-gpui` in the foreground.

```bash
./launch.sh --daemon-only   # Run only the clara-os daemon in the foreground
./launch.sh --ui-only       # Launch clara-gpui without the background daemon
./launch.sh --clean         # Stop recorded PIDs and Clara binaries built under target/
./launch.sh --clean --force # Additionally stop matching processes and port listeners
```

## Configuration

Configuration and state follow XDG directories by default:

- Config: `~/.config/clara-os/clara.toml` (core/persona/inference) and `~/.config/clara-os/clara-gpui.toml` (GPUI UI preferences)
- Data: `~/.local/share/clara-os`
- State/Logs: `~/.local/state/clara-os`

The personal library folder is local data: `~/claraos/library` by default, or the path in `CLARA_LIBRARY_DIR`. It is gitignored and should not be committed.

The default local inference pair is `models/Qwen3.8-27B-IQ3_XXS.gguf` with `models/Qwen3.5-0.8B-Qwen3.8-27B-Draft-Q8_0.gguf` as the speculative draft. Bare filenames are resolved against the repository's `models/` directory; absolute paths and Hugging Face repo IDs are also accepted.

Validate configuration from the command line:

```bash
./target/release/clara-os --check-config
./target/release/clara-gpui --headless-check
```

## Testing & Benchmarks

Run formatting, lints, and all unit tests:

```bash
./rebuild.sh --check --test
```

Run the truth-guard microbenchmark:

```bash
cargo run --release -p clara-core --example truth_guard_bench
```

## License

Dual-licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
