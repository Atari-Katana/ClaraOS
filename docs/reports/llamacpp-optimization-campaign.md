# ClaraOS `llama.cpp` Optimization Campaign Report

## Executive Summary

A full 24-item (`O01`–`O24`) measured optimization campaign was executed on ClaraOS (`/home/davidjackson/claraos`) against the real inference hardware and real `Qwen3.8-27B-IQ3_XXS.gguf` + `Qwen3.5-0.8B-Qwen3.8-27B-Draft-Q8_0.gguf` models.

- **Interactive Throughput (`FINAL_interactive` vs `ORIGINAL`)**: **1.630 → 8.631 tok/s** (**5.30× speedup**, 95% paired bootstrap CI `[5.2960, 5.2960]`), **9,266.2 ms → 438.7 ms** mean TTFT (**-95.3%**), **2.85 → 9.24 tok/s** engine decode, **5.16 → 66.98 tok/s** engine prompt processing, and **4,832.5 ms → 3,333.1 ms** cold model load.
- **Concurrent Aggregate Throughput (`FINAL_concurrent` vs `O21_p1_confirm`, concurrency=4)**: **8.638 → 24.818 agg tok/s** (**2.87× speedup**, opt-in `concurrent` profile via `--parallel 4 --ctx-size 16384 --kv-unified`).
- **Root Cause of Baseline Slowness**: The original `llama-server` binary (`/home/davidjackson/.unsloth/llama.cpp/llama-server`, `b9334` / `192d8ae`) had `libggml-cuda.so` linked against missing `libcudart.so.13` / `libcublas.so.13`, causing `ggml_backend_dl` to fail `dlopen` and silently fall back to CPU-only execution.
- **CUDA 12.9 + Blackwell (`SM 120a`) Build Resolution**: Fedora 44's GCC 15/16 + glibc 2.43 broke `nvcc 12.9` host compilation. Building upstream `llama.cpp` (`5e4fda8ed04607671e9a993a7f029515620c0989`, `b12750`) with **Clang 22.1.8** as `CMAKE_CUDA_COMPILER` (`-DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release`) and a 2-line Clang guard in `ggml/src/ggml-cuda/CMakeLists.txt` produced a native SM 120a CUDA 12.9 binary.

## Environment & Frozen Identities

- **Hardware**: NVIDIA GeForce RTX 5060 Ti (16,311 MiB VRAM, Compute Capability 12.0 / SM 120, driver `620.70.06`), CUDA Toolkit `12.9.86`, AMD Ryzen 9 5900X (12C/24T), 31,998 MiB system RAM.
- **Main Model**: `/home/davidjackson/claraos/models/Qwen3.8-27B-IQ3_XXS.gguf` (SHA-256 `8197eeda6ebc33ca563e94cf8bfb2af7e1aa660b587d3e325e23a6413f7c67eb`).
- **Draft Model**: `/home/davidjackson/claraos/models/Qwen3.5-0.8B-Qwen3.8-27B-Draft-Q8_0.gguf` (SHA-256 `dba6219782fc27e6e3408968adc6404761beeb67089a28e62bca4f0f4a52e875`).
- **Installed Accepted Binary**: `/home/davidjackson/.local/share/clara-os/llama-cuda-sm120/bin/llama-server` (`version: 1.0.0-dev (build 12750, commit 5e4fda8ed)`).
- **Branches**:
  - `opt/llamacpp-original` (`5efd48e039cb9e09f7f655ba7e66e753e900c28f6`): Snapshot of initial dirty working state.
  - `opt/llamacpp-campaign`: Integrated optimization branch.
- **Note on VRAM telemetry**: `nvidia-smi --query-gpu=memory.used` returned `[N/A]` / unavailable in `harness.py`'s `query_vram_mib()`, so `vram_loaded_mib` is recorded as `null` rather than estimated.

## Accepted Configuration

- **Default Interactive Profile**:
  - `GGML_CUDA_GRAPH_OPT=1`
  - `--ctx-size 4096 --n-gpu-layers 99 --parallel 1 --reasoning off -fa on --backend-sampling -ctk q8_0 -ctv q8_0 --spec-draft-model ... --spec-draft-n-max 2`
- **Opt-In Concurrent Profile** (`cfg.parallel > 1` in `crates/clara-inference/src/llamacpp.rs` or `CLARA_LLAMA_CONCURRENT=1` in `launch-gpui.sh`):
  - `--parallel 4 --ctx-size 16384 --kv-unified` (preserves default interactive profile when unset).

## Full 24-Item Optimization Register (`O01`–`O24`)

| ID | Optimization | Profile | Status | Baseline (tok/s) | Candidate (tok/s) | Ratio | Key Evidence / Notes |
|---|---|---|---|---:|---:|---:|---|
| O01 | Update `llama.cpp` revision (`5e4fda8ed0` / `b12750`) | interactive | **KEPT** | 1.630 | 8.299 | 5.09× | Required for `Qwen3.8-27B` `nextn_predict_layers=1` and SM 120a support |
| O02 | Native CUDA SM 120a build (`Clang 22.1.8`, `Release`, `GGML_NATIVE=ON`) | interactive | **KEPT** | 1.630 | 8.299 | 5.09× | Fixed `ORIGINAL` silent CPU fallback (`libcudart.so.13` missing) |
| O03 | Full GPU offload (`--n-gpu-layers 99` / `all`) | interactive | ALREADY_ENABLED | 8.299 | 8.304 | 1.0006 | `--n-gpu-layers 99` already offloaded 100% of layers |
| O04 | FlashAttention (`-fa on`) | interactive | **KEPT** | 8.304 | 8.346 | 1.0057 | 95% paired bootstrap CI `[1.0009, 1.0125]` |
| O05 | CUDA Graphs | interactive | ALREADY_ENABLED | 8.299 | 8.299 | 1.0000 | `USE_GRAPHS = 1` (`664` graphs reused, `0` reallocs in `O01_O02.log`) |
| O06 | CUDA Graph optimization (`GGML_CUDA_GRAPH_OPT=1`) | interactive | **KEPT** | 8.346 | 8.578 | 1.0277 | 95% paired bootstrap CI `[1.0210, 1.0326]` |
| O07 | Backend sampling (`--backend-sampling`) | interactive | **KEPT** | 8.578 | 8.586 | 1.0009 | 95% paired bootstrap CI `[1.0007, 1.0011]` |
| O08 | CPU thread count (`-t 1,2,4,6,8,12`) | interactive | REVERTED_NO_GAIN | 8.586 | 8.585 | 0.9999 | Screening `-t 1..12` ranged `8.576`–`8.585` tok/s |
| O09 | Alternative quant (`Qwen3.8-27B-UD-IQ3_XXS.gguf`) | interactive | REVERTED_NO_GAIN | 8.638 | 7.171 | 0.8302 | `UD-IQ3_XXS` was slower (`7.171` vs `8.638` tok/s, TTFT `493.0` ms) |
| O10 | KV cache quantization (`-ctk q8_0 -ctv q8_0` vs `q4_0`) | interactive | **KEPT** | 8.586 | 8.638 | 1.0061 | `q8_0` (`8.638`) beat `q4_0` (`8.619`) & baseline; 95% CI `[1.0059, 1.0063]` |
| O11 | FlashAttention quantized KV kernels (`GGML_CUDA_FA_QUANTS`) | interactive | ALREADY_ENABLED | 8.638 | 8.638 | 1.0000 | `f16;q4_0;q8_0;bf16;f8_e4m3` compiled in; `NO_FA_FALLBACK` in logs |
| O12 | `MXFP4` / `NVFP4` quantization | interactive | NOT_APPLICABLE | 8.638 | — | — | No supported `MXFP4`/`NVFP4` GGUF of `Qwen3.8-27B` locally |
| O13 | Batch / ubatch sizing (`-b 2048 -ub 128,256,512,1024`) | interactive | REVERTED_NO_GAIN | 8.638 | 8.639 | 1.0001 | `ub128=8.639`, `ub256=8.635`, `ub512=8.534`, `ub1024=8.450` |
| O14 | Active context budgeting (`fit_chat_context`) | interactive | ALREADY_ENABLED | 8.638 | 8.638 | 1.0000 | `crates/clara-gpui/src/backend.rs` budgets tokens & preserves system prompt |
| O15 | Stable prompt prefix & KV prefix caching (`--cache-prompt`) | interactive | ALREADY_ENABLED | 8.638 | 8.638 | 1.0000 | Enabled by default; `3` `cache_hit_requests` per rep verified |
| O16 | RAM prompt cache (`--cache-ram`) & `--cache-reuse` | interactive | ALREADY_ENABLED | 7.167 | 8.638 | 1.2052 | Default `--cache-ram 8192` beats `--cache-ram 0` (`7.167`, +20.5%); `--cache-reuse 256` gave `8.629` |
| O17 | Draft-model speculative decoding (`Qwen3.5-0.8B-Q8_0`) | interactive | ALREADY_ENABLED | 8.461 | 8.638 | 1.0209 | Draft `n_max=2` (`8.638`) beats no-draft (`8.461` tok/s) |
| O18 | Speculative draft depth (`--spec-draft-n-max 4,6,8`) | interactive | REVERTED_NO_GAIN | 8.638 | 8.411 | 0.9737 | `n_max=4` (`8.411`), `6` (`8.349`), `8` (`8.345`) all slower than `n_max=2` |
| O19 | N-gram / suffix speculation (`--spec-type ngram-mod`) | interactive | REVERTED_NO_GAIN | 8.61 | 8.60 | 0.9988 | Repeated-prompt screening hit `26.27` tok/s (memorized repeats), but 10-unique-prompt check showed `8.60` vs `8.61` tok/s |
| O20 | Target-trained speculation (`EAGLE-3` / `DFlash` / `MTP`) | interactive | NOT_APPLICABLE | 8.638 | — | — | `qwen35` in `llama.cpp` ignores `blk.64.nextn.*` MTP weights; no local `Qwen3.8-27B` EAGLE-3/DFlash GGUF |
| O21 | Multi-slot concurrency (`--parallel 4 --ctx-size 16384`) | concurrent | **KEPT_CONCURRENT** | 8.638 | 16.342 | 1.8918 | 95% CI `[1.8839, 1.8988]` at `concurrency=4` |
| O22 | Unified KV cache (`--kv-unified` with `--parallel 4`) | concurrent | **KEPT_CONCURRENT** | 16.342 | 24.022 | 1.4700 | 95% CI `[1.4639, 1.4770]`; `FINAL_concurrent=24.818` agg tok/s |
| O23 | CUDA Graph chunk size (`GGML_CUDA_GRAPH_CHUNK_SIZE=0..1024`) | interactive | REVERTED_NO_GAIN | 8.638 | 8.568 | 0.9919 | `0=8.324`, `256=8.359`, `512=8.356`, `1024=8.568`; default wins |
| O24 | Force MMQ / cuBLAS (`GGML_CUDA_FORCE_MMQ` / `FORCE_CUBLAS`) | interactive | REVERTED_NO_GAIN | 8.638 | 8.631 | 0.9992 | `MMQ=8.631` (`[0.9990, 0.9994]`), `cuBLAS=8.060` (`[0.9330, 0.9333]`) |

## Final Integration & Verification Gate

- **Unit & Integration Tests**: `cargo +nightly test --offline -p clara-inference -p clara-gpui` passed all 11 `clara-gpui` tests and all 6 `clara-inference` tests (`0` failed, `0` ignored).
- **Live Backend Integration**: `CLARA_TEST_MODEL=/home/davidjackson/claraos/models/Qwen3.8-27B-IQ3_XXS.gguf cargo +nightly test --offline -p clara-inference --test dreadnought_live` passed `live_llamacpp_load_stream_cancel_long_ctx_and_unload` in `8.70s`.
- **Launcher Preflight**: `./launch-gpui.sh --check-only` passed (`OK: clara-gpui headless check passed (persona='Clara Pennington', engine='llama.cpp', malformed=false)`).
- **Sustained Session**: 8 consecutive multi-turn chat requests on the installed server passed (`8/8` turns succeeded).
- **Final Benchmarks**:
  - `FINAL_interactive` (10 reps): `8.631 tok/s`, `438.7 ms` mean TTFT, `3,333.1 ms` cold load, `smoke_ok=true`, `correctness_ok=true`.
  - `FINAL_concurrent` (5 reps, concurrency=4): `24.818 agg tok/s`, `4,117.7 ms` cold load, `smoke_ok=true`, `correctness_ok=true`.

## Reproduction & Rollback Guide

- **Campaign Artifacts**: `/home/davidjackson/claraos-llamacpp-campaign/` contains `harness.py`, `original_manifest.json`, `ledger.json`, `summary.csv`, `report.md`, `raw/*.json`, `logs/*.log`, and `builds/`.
- **Rollback to `ORIGINAL`**:
  ```bash
  git checkout opt/llamacpp-original
  ```
  and set `LLAMA_SERVER_BIN=$HOME/.unsloth/llama.cpp/llama-server`.
