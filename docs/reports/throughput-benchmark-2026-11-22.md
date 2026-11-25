# ClaraOS and Dreadnought Throughput Benchmark

Date: 2026-11-22  
Machine: BEATRICE, NVIDIA GeForce RTX 5060 Ti (16,311 MiB), driver 620.70.06

## Result

The model engine, not ClaraOS transport, determines steady-state generation throughput in this test. Direct Dreadnought produced a median 20.993 tokens/s. The matched Clara inference adapter plus Dreadnought produced 20.987 tokens/s, a difference of 0.03%. The complete headless GPUI command, batching, and event path produced 21.094 tokens/s; the small positive difference is run-to-run noise, not an application speedup.

The complete GPUI path had a median TTFT of 181.177 ms. Direct Dreadnought had a median TTFT of 168.252 ms. The observed difference was 12.925 ms, although these two sets were run in separate phases. In the strictly interleaved comparison, the Clara inference adapter added only 0.172 ms to median TTFT.

| Path | Measured runs | TTFT p50 | TTFT p95 | Decode TPS p50 | TPS range | Total p50 | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| ClaraOS pipeline only, deterministic fixture | 9 | 0.152 ms | 0.202 ms | 1.89M event tokens/s | 1.82M–1.97M | 0.185 ms | 0 |
| Dreadnought direct HTTP/SSE | 9 | 168.252 ms | 172.825 ms | 20.993 | 20.808–21.287 | 3,169.130 ms | 0 |
| Clara inference adapter + Dreadnought | 9 | 168.424 ms | 171.363 ms | 20.987 | 20.778–21.287 | 3,170.296 ms | 0 |
| ClaraOS GPUI backend + Dreadnought | 9 | 181.177 ms | 181.603 ms | 21.094 | 20.572–21.215 | 3,167.857 ms | 0 |

The standalone ClaraOS row is an application-pipeline ceiling, not generative model throughput. ClaraOS does not contain a model runtime; it calls Dreadnought. The fixture emitted 64 already-generated SSE events in one local write, so its very large TPS number is timer- and fixture-limited. It is useful only to show that Clara's adapter is not a 21 TPS bottleneck.

## Method

- One warm-up followed by nine measured runs per path.
- Prompt: `Write exactly 50 words explaining why Rust is useful for systems programming.`
- Output ceiling: 64 tokens.
- Temperature: 0.0.
- Context capacity: 2,048 tokens.
- Target and draft remained resident for the measured warm runs.
- Direct Dreadnought and Clara-adapter requests were alternated to reduce cache and thermal ordering bias.
- GPUI measurements used the real backend command queue, context budgeting, stream-delta batching, and event channel without opening a window.
- p95 is nearest-rank over the nine measured samples.
- TTFT is wall time from request submission to the first nonempty generated-content event.
- Decode TPS is `(generated tokens - 1) / (completion time - first-token time)`. Dreadnought emitted cumulative generated-token counts before text coalescing; these are not SSE chunk counts.

This is a warm throughput benchmark, not a cold model-load benchmark. It does not measure answer quality, long-context prefill, concurrent workloads, or cancellation latency.

## Runtime fingerprint

| Item | Value |
|---|---|
| ClaraOS branch / base commit | `fix/gpui-latency` / `8fe0899a5ad8c5726b7994056f5d1356806440f2` |
| GPUI benchmark binary SHA-256 | `712d611447f08b2ea256da492218680c7b2c4fde202d9c0c710d08399170b17b` |
| Dreadnought candidate branch / base commit | `clara-context-candidate` / `f51a5deda6e9cecee00d66d17419f751c5a48318` |
| Dreadnought binary SHA-256 | `04ccdc28b7046cd2c1daa3f1c95422eaffba08881f6e4cee68b37712474e346b` |
| Target model | `Qwen3.8-27B-IQ3_XXS.gguf` |
| Target SHA-256 | `8197eeda6ebc33ca563e94cf8bfb2af7e1aa660b587d3e325e23a6413f7c67eb` |
| Draft model | `Qwen3.5-0.8B-Qwen3.8-27B-Draft-Q8_0.gguf` |
| Draft SHA-256 | `dba6219782fc27e6e3408968adc6404761beeb67089a28e62bca4f0f4a52e875` |
| Speculation | active, depth 2 |
| Post-run radix hit rate | 0.5807 |
| Post-run speculative mean tokens/step | 1.9103 |
| Post-run speculative alpha | 0.4552 |

The candidate Dreadnought build adds cumulative completion-token counts to streaming events so TPS can be measured from actual generated tokens. The ClaraOS working tree also contains the latency and correctness fixes under evaluation; neither working tree was committed by this benchmark.

## Commands

Engine environment:

```bash
export DREADNOUGHT_BIND=127.0.0.1:18089
export DREADNOUGHT_DATA_DIR=/tmp/clara-throughput-data
export DREADNOUGHT_UNIX_SOCKET=/tmp/clara-throughput.sock
export DREADNOUGHT_MAX_CTX=2048
export DREADNOUGHT_SPEC_ENABLED=1
export DREADNOUGHT_SPEC_DEPTH=2
export DREADNOUGHT_TARGET_MODEL=/home/davidjackson/claraos/models/Qwen3.8-27B-IQ3_XXS.gguf
export DREADNOUGHT_DRAFT_MODEL=/home/davidjackson/claraos/models/Qwen3.5-0.8B-Qwen3.8-27B-Draft-Q8_0.gguf
/home/davidjackson/dreadnought-clara-context/target/release/dreadnought
```

Standalone pipeline, direct engine, and matched adapter run:

```bash
DREADNOUGHT_URL=http://127.0.0.1:18089 \
CLARA_BENCH_OUTPUT=docs/reports/throughput-benchmark-2026-11-22.jsonl \
cargo run --release -p clara-bench --example throughput_bench
```

Complete GPUI backend plus engine run:

```bash
DREADNOUGHT_URL=http://127.0.0.1:18089 \
CLARA_BENCH_OUTPUT=docs/reports/gpui-throughput-benchmark-2026-11-22.jsonl \
target/release/clara-gpui --throughput-bench
```

## Verification

- `cargo test -p clara-inference --tests --offline`: passed (6 tests total).
- `cargo +nightly test -p clara-gpui --offline`: passed (11 tests).
- `cargo +nightly clippy -p clara-gpui --tests --offline -- -D warnings`: passed.
- `cargo clippy -p clara-bench --example throughput_bench --offline -- -D warnings`: passed.
- `cargo clippy -p dreadnought-server --lib --offline -- -D warnings`: passed.

## Interpretation

| Observation | Status | Interpretation |
|---|---|---|
| Adapter TPS is 0.03% below direct TPS | Measured, interleaved | Clara's inference adapter adds no material decode-throughput loss in this workload. |
| Adapter median TTFT is 0.172 ms above direct | Measured, interleaved | HTTP/SSE parsing and callback overhead is negligible here. |
| Full GPUI median TTFT is 12.925 ms above the direct set | Measured in separate phases | The command/batching/event path adds modest first-visible-text latency; a tightly interleaved GPUI/direct run would be needed to attribute every millisecond. |
| Full GPUI and direct decode TPS are approximately 21 | Measured | Once generation begins, application processing is not the throughput bottleneck. |
| Longer conversation history will increase TTFT | Not tested here | This short, fixed prompt does not exercise growing-context prefill. |

Raw samples are retained in `throughput-benchmark-2026-11-22.jsonl` and `gpui-throughput-benchmark-2026-11-22.jsonl` beside this report.
