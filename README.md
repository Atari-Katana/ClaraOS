# Clara OS

**Clara OS** is a local-first, persistent autonomous cognitive system and desktop companion written in pure Rust. It is built around the **Clara Pennington** persona and uses **Dreadnought** as its mandatory local inference engine.

## Workspace Architecture

Clara OS is organized as a Cargo workspace under `crates/`:

| Crate | Purpose |
|---|---|
| `clara-core` | XDG path resolution, TOML configuration (`ClaraConfig`, `PersonaConfig`), and temporal records |
| `clara-inference` | Dreadnought HTTP/SSE client, managed process lifecycle, and priority `InferenceScheduler` |
| `clara-supervisor` | Lifecycle state machine, resource quotas, checkpoints, and persistent emergency stop |
| `clara-memory` | SQLite + `usearch` vector memory engine with verification and audit history |
| `clara-cognition` | Bounded autonomous cognitive loop (`CognitiveLoop`, `DreadnoughtReasoner`, hourly token/cycle budgets) |
| `clara-bureau` | Policy-enforced subagent delegation and crash recovery |
| `clara-uto` | Unified Temporal Orchestrator for TODOs, calendar events, and daily routines |
| `clara-curiosity` | Interest discovery and exploration tracking |
| `clara-projects` | Multi-step project and artifact management |
| `clara-sandbox` | Sandboxed command runner |
| `clara-observatory` | SHA-256 hash-chained audit store and longitudinal summaries |
| `clara-conversation` | Session coordination and quiet-hours-aware notifications |
| `clara-voice` | Clause chunking and barge-in-capable voice turn pipeline |
| `clara-daemon` | Headless supervisor daemon binary (`clara-os`) |
| `clara-ui` | Iced desktop interface |
| `clara-gpui` | Native Linux GPUI desktop prototype (`clara-gpui`) with live Dreadnought streaming, Preferences panel, and Reasoning Effort selector |
| `clara-bench` | Stage benchmarks and end-to-end acceptance harnesses |

## Prerequisites

- **Rust (stable >= 1.82)** for all core crates, `clara-os`, and `clara-ui`
- **Rust `nightly` toolchain** for `clara-gpui` (`gpui-pre = 0.3.12`)
- **Dreadnought** inference server binary (e.g. `DREADNOUGHT_BIN=/path/to/dreadnought`) and a local GGUF model
- **Linux desktop** (Wayland or X11) for the GUI applications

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

`launch-gpui.sh` connects to an existing Dreadnought server at `DREADNOUGHT_URL` (or `127.0.0.1:8080`) or starts Dreadnought automatically using the model settings in `clara.toml`.

### Iced UI & Daemon

```bash
./launch.sh
```

## Configuration

Configuration and state follow XDG directories by default:

- Config: `~/.config/clara-os/clara.toml` (core/persona/inference) and `~/.config/clara-os/clara-gpui.toml` (GPUI UI preferences)
- Data: `~/.local/share/clara-os`
- State/Logs: `~/.local/state/clara-os`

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

Run the Dreadnought throughput benchmark (`TTFT` and `TPS`):

```bash
DREADNOUGHT_BIN=/path/to/dreadnought \
CLARA_TEST_MODEL=/path/to/model.gguf \
cargo run --release --offline -p clara-bench --example stage2_dreadnought_bench
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
