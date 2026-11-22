# Clara OS — GPUI Desktop Prototype ADR

## Decision
Implement the `clara-gpui` desktop prototype as an independent workspace crate (`crates/clara-gpui`) using:
- `gpui = { package = "gpui-pre", version = "=0.3.12" }` and `gpui_platform = { package = "gpui-pre-platform", version = "=0.3.12" }` (Apache-2.0)
- `gpui-component = { version = "=0.10.0", default-features = false }` (Apache-2.0)

`gpui 0.2.2` on crates.io pulls `xattr 0.2.3` via `zed-async-tar 0.5.0-zed`, which fails to compile against `libc 0.2.191` on Linux (`ENOATTR` removed on x86_64 GNU). `gpui-component 0.10.0` pins `gpui-pre =0.3.12`, which resolves cleanly against the workspace's `Cargo.lock` and provides `Textarea`, `Input`, `Button`, `Checkbox`, `TextView` (selectable markdown), and `Root`, with the tradeoff that `gpui-pre 0.3.12` requires the Rust `nightly` toolchain (`#![feature(cold_path)]`) while the rest of `claraos` remains on `stable`.

## Service Boundaries & Limitations
- **Inference & Cancellation**: `clara-inference::InferenceScheduler` currently wraps only non-streaming `DreadnoughtBackend::generate`. `clara-gpui` isolates inference behind `crates/clara-gpui/src/backend.rs` (`BackendBridge` + `BackendCommand`/`BackendEvent` over bounded `mpsc(128)` channels on a dedicated Tokio thread) calling `DreadnoughtBackend::generate_stream` directly. Dropping the SSE stream on `Stop Response` propagates to `dreadnought-sched/src/scheduler.rs`, which detects `response_tx.send().is_err()`, sets `FinishReason::Aborted`, and retires the sequence. Dreadnought does not expose a separate `/v1/cancel` endpoint; cancellation takes effect at the next emitted delta step.
- **Supervisor**: Connected to `clara_supervisor::SupervisorStore` (`supervisor.sqlite3`) for authoritative `Emergency Stop` state and lifecycle status, kept distinct from chat `Stop Response`.
- **Persistence**: Conversation transcript is **session-only** in memory (`ConversationState`); XDG preferences (`clara.toml` + `clara-gpui.toml`) are validated and saved atomically, preserving malformed files without overwriting.
- **Existing Interface**: `crates/clara-ui` (Iced) and `./launch.sh` remain untouched; evaluate with `./launch-gpui.sh`.
