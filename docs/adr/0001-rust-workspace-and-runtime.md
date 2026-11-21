# ADR 0001: Pure-Rust Cargo Workspace & Async Runtime

- **Status:** Accepted
- **Context:** Clara OS requires a persistent, low-overhead, location-agnostic Linux daemon with zero Python runtime or build dependencies.
- **Decision:** Use Rust stable (`edition = "2021"`, MSRV `1.82`) with a Cargo workspace (`clara-core`, `clara-daemon`, `clara-bench`, and future subsystem crates). Use `tokio` for the event-driven async supervisor, `tracing` + `tracing-subscriber` for structured observability, and `#![forbid(unsafe_code)]` at the workspace lint level (isolating any future audited FFI into dedicated crates if ever required).
- **Consequences:** Single-language build, deterministic `Cargo.lock`, fast startup, low idle RAM/CPU, and strict compile-time safety.
