# ADR 0002: Dreadnought Mandatory Generative Inference Engine

- **Status:** Accepted (Binding per Amendment 003)
- **Context:** Clara OS needs a local, high-performance generative inference engine without Python dependencies. Local inspection of `/home/davidjackson/dreadnought` (commit `f51a5de`) confirms Dreadnought 1.0 is a pure-Rust (`MIT OR Apache-2.0`, edition 2021, `rust-version = "1.82"`) inference workspace (`dreadnought-core`, `dreadnought-radix`, `dreadnought-sched`, `dreadnought-speculate`, `dreadnought-kernels`, `dreadnought-ipc-client`, `dreadnought-server`) using `cudarc`, `cubecl`, `safetensors`, `memmap2`, `redb`, `tokio`, and `axum`.
- **Decision:** Dreadnought is the sole required production generative inference engine for Clara OS. `clara-inference` (Stage 2) will integrate Dreadnought via a clean Rust-native adapter without modifying or coupling to Archive-AI.
- **Consequences:** Pure-Rust end-to-end generative inference stack; speculative decoding and GPU offload will be enabled only after real Stage 2 verification and benchmarking on the target RTX 5060 Ti.
