# ADR 0005: Linux Isolation & Native Rust GUI Candidates

- **Status:** Proposed (to be finalized in Stages 9 and 12)
- **Context:** Clara OS runs on Linux desktop (Wayland / COSMIC observed on host) and requires sandboxed computer autonomy and a native Rust UI.
- **Decision:**
  - **Isolation (Stage 9):** Evaluate and compose Linux namespaces, Bubblewrap (`/usr/bin/bwrap` verified present), seccomp, and cgroups v2 with default-deny filesystem/network policy.
  - **GUI (Stage 12):** Evaluate `iced` vs `slint` for native Rust, Wayland/high-DPI support, accessibility (`accesskit`), and responsiveness during inference.
- **Consequences:** Zero Python/Electron overhead; native desktop integration with strict capability boundaries.
