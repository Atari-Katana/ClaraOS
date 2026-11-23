# mini-vLLM Primary Inference Engine Design

Date: 2026-11-22  
Status: Proposed  
Upstream: `jianzhnie/mini-vllm` pinned at `7b54f0ae17e90dff88b9c1f5ce143b214b5dd0f0`  
Model: `Qwen/Qwen3-4B` pinned at Hugging Face revision `1cfa9a7208912126459214e8b04321603b3df60c`

## Intent

Replace Dreadnought with `jianzhnie/mini-vllm` as ClaraOS's only production generative inference engine. The migration is for David's local ClaraOS installation on BEATRICE (RTX 5060 Ti 16 GB) and must retain responsive streamed chat, bounded context, cancellation, truthful TTFT/TPS metrics, and the existing memory/autonomy direction.

## Goals

- Make mini-vLLM the default and only active inference engine in GPUI, Iced, conversation, Bureau, scheduler, launchers, configuration, tests, and benchmarks.
- Run `Qwen/Qwen3-4B` in BF16 on the local CUDA GPU, with an explicit local Hugging Face cache and no silent model substitution.
- Add a Clara-owned, pinned Python service around mini-vLLM because upstream exposes an in-process Python API rather than an HTTP server.
- Preserve exact tokenizer/template-based context accounting, incremental SSE delivery, generated-token counts, health/resource reporting, request cancellation, and clean shutdown.
- Remove active Dreadnought source modules, types, environment variables, endpoints, UI copy, launcher behavior, and test names.
- Produce matched direct-engine and full-Clara before/after benchmarks with raw samples and runtime fingerprints.

## Non-goals

- Reuse the current Qwen3.8 27B GGUF or its draft GGUF; mini-vLLM does not load GGUF or Qwen3.5/Qwen3.8 hybrid models.
- Add quantized-weight loaders, speculative decoding, or a new model architecture to mini-vLLM in this phase.
- Claim Qwen3-4B quality parity with the current 27B model.
- Preserve a runtime fallback to Dreadnought.
- Rewrite ClaraOS subsystems unrelated to inference.

## Anti-goals

- Do not call mini-vLLM's blocking `generate()` once per request and display only the final answer.
- Do not count SSE chunks or text callbacks as tokens.
- Do not download or trust arbitrary remote model code during ordinary launch.
- Do not install Python packages into the user's global interpreter.
- Do not hide model download, load time, test gaps, OOMs, or quality regressions.

## Constraints

- Retain Rust for ClaraOS and use Python only for the mini-vLLM service boundary.
- Pin upstream mini-vLLM by immutable commit and lock all Python dependencies in a project-local `uv` environment.
- Default model: `Qwen/Qwen3-4B` at revision `1cfa9a7208912126459214e8b04321603b3df60c`; default context: 4,096 tokens; tensor parallel size: 1; remote code trust: false.
- Qwen thinking mode is disabled in the chat template for this phase. Clara's reasoning selector continues to control explicit prompt guidance and output ceilings; `<think>` markup is neither requested nor shown.
- The 16 GB GPU must have explicit memory headroom for KV cache and rendering/desktop use. Startup must fail clearly on OOM rather than lowering precision, context, or model silently.
- Existing dirty worktree changes are preserved. Historical diagnosis and benchmark reports remain as evidence but are marked superseded where they describe the old engine.
- Configuration becomes engine-neutral: `inference.engine = "mini-vllm"`, `inference.endpoint`, `inference.default_model`, and `inference.max_context_tokens`. Draft/speculation settings are removed.
- Existing configuration with any other engine value must produce an actionable migration error; it must not launch the old engine.

## Approaches Considered

### 1. Pinned upstream dependency plus Clara-owned service — selected

Keep mini-vLLM at a pinned upstream commit in a locked Python environment. Build a small Clara service that owns its engine instance, chat-template serialization, request queue, decode loop, HTTP/SSE contract, metrics, and cancellation. Clara's Rust adapter talks only to this stable local contract.

This avoids copying the entire upstream codebase while giving Clara a testable compatibility layer. The service may use mini-vLLM's `add_request`, `step`, tokenizer, scheduler state, and block manager at the pinned commit. Those internal dependencies are covered by contract tests and upgraded deliberately.

### 2. Vendor and modify all mini-vLLM source

This would make streaming and cancellation changes easier to implement inside the engine, but would add a large Python/Triton codebase to ClaraOS and create a permanent merge burden. It is unnecessary for a first working Qwen3-4B migration.

### 3. Blocking subprocess per response

This is simpler but reloads or serializes model work poorly, cannot deliver real token streaming, and makes cancellation and scheduling unreliable. It conflicts with the responsiveness goal.

## Architecture

```text
GPUI / Iced / Conversation / Bureau
                 |
       clara-inference scheduler
                 |
          MiniVllmBackend (Rust)
                 |  HTTP + SSE on loopback
     clara-mini-vllm service (Python)
                 |
      pinned minivllm.LLMEngine
                 |
         Qwen/Qwen3-4B BF16
```

### Python service

Create `services/mini-vllm/` with its own `pyproject.toml`, `uv.lock`, package, tests, and executable module. The locked dependency references upstream commit `7b54f0ae17e90dff88b9c1f5ce143b214b5dd0f0`.

The service owns one long-lived engine and a single decode-loop thread. HTTP handlers submit requests to that loop; they never call GPU code concurrently. The loop admits bounded requests, calls mini-vLLM one step at a time, diffs completion token IDs, decodes only complete tokenizer byte sequences, and sends ordered per-request events through bounded queues. A disconnected/cancelled request is removed at the next safe step boundary and its KV blocks are released.

Every client generates a UUID request ID before submission and includes it in the chat request. The same ID appears in every stream event and is the key for cancellation, including cancellation while the client is waiting for response headers. Duplicate active IDs are rejected; cancel for an unknown or already-finished ID is idempotent.

All callers send an explicit priority. Admission order is conversation, user-requested tools, autonomous projects/Bureau, then maintenance. Decode steps already admitted to a batch run to the next safe step boundary; phase one does not attempt unsafe mid-kernel preemption. Aging prevents indefinite starvation within the lower classes.

Service endpoints:

- `GET /health`: readiness, engine name/version, pinned upstream commit, loaded model, effective context, device, and load state.
- `GET /metrics`: active/queued request counts, memory, cumulative prompt/generated tokens, and engine timing counters.
- `POST /v1/tokenize`: accepts structured chat messages plus reserved output tokens; applies the model's real chat template and returns exact input count and effective context.
- `POST /v1/chat/completions`: Clara/OpenAI-style streaming chat request containing the client-generated request ID and priority. SSE events carry text delta, cumulative generated-token count, finish reason, and request ID.
- `POST /v1/requests/{request_id}/cancel`: idempotent cancellation acknowledged immediately and completed at a reported engine-safe boundary.

The service binds loopback only by default. It rejects oversized prompts before engine admission and rejects unsupported request parameters instead of ignoring them.

### Rust adapter

Replace `dreadnought.rs` with `mini_vllm.rs` and expose `MiniVllmBackend` and `MiniVllmConfig`. Preserve Clara's existing backend-facing request/response types where they are genuinely engine-neutral. Rename engine-specific health and telemetry fields.

The adapter manages either a configured existing endpoint or the project-local Python service process. Request-wide timeout and cancellation cover connect, headers, error bodies, and streaming. UTF-8/SSE framing remains incremental and lossless. Completion metrics use service token IDs/counts, never chunk counts.

### Scheduler and consumers

Rename Dreadnought-specific production executors/responders to engine-neutral names:

- `DreadnoughtChatResponder` becomes `InferenceChatResponder`.
- `DreadnoughtBureauExecutor` becomes `InferenceBureauExecutor`.
- `InferenceScheduler` owns `Arc<MiniVllmBackend>` in this phase.

GPUI remains on its current direct streaming path initially, using the same backend contract and context budget. The existing scheduler remains available for conversation/Bureau integration; this migration does not add a second scheduler.

### Configuration and launch

The primary launcher creates/synchronizes `services/mini-vllm/.venv` using the frozen lock, verifies CUDA/PyTorch, resolves the explicit Hugging Face model cache and pinned model revision, starts the service, waits for model-ready health, then launches Clara. `--check-only` performs dependency/model/disk checks without loading weights.

Environment variables use the `MINIVLLM_` prefix, including endpoint, model, context, device-memory utilization, cache directory, host, and port. All `DREADNOUGHT_` handling is removed from active launch scripts.

The launcher must not download a multi-gigabyte model without a clear first-run message showing model ID, destination, and expected operation. If the model is absent, the setup command downloads it explicitly before launch.

### Model and quality

`Qwen/Qwen3-4B` at revision `1cfa9a7208912126459214e8b04321603b3df60c` is the initial supported production model because mini-vLLM registers Qwen3 and an unquantized 4B BF16 model leaves materially more headroom than 8B on a 16 GB GPU. The default device-memory utilization is 0.80. Startup health must report at least 2 GiB of unallocated VRAM after model and KV-cache initialization; otherwise startup fails with the measured allocation and remediation options. The full transcript remains durable, while the existing exact-token context budget keeps each request within 4,096 tokens.

Acceptance includes a checked-in deterministic corpus covering persona/instruction following, corrections, long-answer coherence, repeated-turn continuity, tool/Bureau JSON prompts, and memory cases. Each case defines required facts/constraints and forbidden failures; deterministic cases pass only when all required assertions hold. Five open-ended cases receive a recorded human comparison against the preserved 27B outputs using instruction adherence, factual consistency, coherence, and persona continuity on a 1–5 rubric. The migration passes when every deterministic case passes, no safety/tool-format regression occurs, and no open-ended category drops by more than one point in median. The report publishes prompts, settings, outputs or hashes where private content prevents publication, and individual scores. Failure blocks declaring the migration complete but does not silently restore the removed engine.

## Removal Scope

Delete the active Dreadnought adapter module and live tests. Remove its config fields, environment variables, launch/build logic, UI labels, scheduler type names, conversation/Bureau type names, and benchmark path names. Rename files where their purpose remains valid; delete engine-specific tests whose behavior is replaced by mini-vLLM contract tests.

Historical reports and plans stay in `docs/reports/` as immutable evidence. Add a short banner to the relevant old performance report stating that it benchmarks the superseded engine. External sibling Dreadnought repositories and binaries are outside this repository and are not deleted.

The migration also supersedes the binding engine and no-Python decisions in `Clara_OS_Master_Plan.md`, `docs/adr/0001-rust-workspace-and-runtime.md`, and `docs/adr/0002-dreadnought-inference-engine.md`. Add a new accepted ADR for the mini-vLLM service, mark ADR 0002 superseded, amend the master plan, architecture, threat model, CI dependency policy, and README so the repository has one coherent governing architecture. Historical evidence reports are not rewritten as if the earlier decisions never existed.

## Failure Handling

- Missing Python, `uv`, CUDA, model files, or incompatible PyTorch: fail before opening the UI with an exact remediation command.
- Service starts but model loading fails/OOMs: retain complete logs, return unhealthy, and stop launch.
- Service dies during chat: preserve the user's draft, surface an engine-unavailable error, and allow restart.
- Request exceeds context: return exact input/reserved/capacity counts without submitting it.
- Client disconnect/cancel: stop delivery immediately, release engine state at the next safe step, and record cancellation latency.
- Slow UI consumer: bounded lossless accumulation preserves content without unbounded event growth.

## Verification and Acceptance

### Automated

- Python unit tests for chat serialization, exact token counts, SSE framing, Unicode token boundaries, cancellation, queue bounds, and engine-state release.
- Python contract tests against a fake step engine, plus a CUDA integration test against a small Qwen3 model when available.
- Rust adapter tests for health, timeout before headers, malformed SSE, split UTF-8, cancellation, exact counts, and process lifecycle.
- Existing GPUI tests for stalled probes, context pruning, backpressure, request IDs, and draft restoration updated to mini-vLLM names/contracts.
- Workspace formatting, Rust tests/clippy, Python tests/ruff/mypy, release builds, and launch-script syntax checks.

### Runtime

- Fresh install and warm relaunch using the pinned environment and model fingerprint.
- Preserve the 2026-11-22 27B/Dreadnought benchmark as the experienced-system baseline, with its original prompt, 64-token ceiling, temperature 0, and single-request concurrency. For mini-vLLM overhead attribution, alternate direct-service and full-GPUI requests using the same pinned Qwen3-4B process, exact serialized prompt, sampling settings, and single-request concurrency.
- One warm-up plus at least nine measured runs for screening; at least 30 warm runs for the final representative direct-service and full-GPUI comparison.
- Report p50/p95 TTFT, decode TPS from actual generated tokens, total latency, failure count, GPU memory, prompt/output tokens, and all fingerprints.
- Verify Send acknowledgement, first-visible text, Stop-to-compute termination, Unicode streaming, growing conversations, and 30 minutes of interactive/idle use.

### Initial targets

- Zero dropped, duplicated, reordered, or corrupted streamed text.
- Every submitted request satisfies exact input plus reserved output capacity.
- UI acknowledgement under 100 ms p95 and received-text-to-display under 50 ms p95.
- Clara application overhead no more than 250 ms median above matched direct mini-vLLM service replay.
- Decode delivery loss no more than 5% against matched direct service throughput.
- Cancellation reports both immediate UI acknowledgement and measured engine termination.

## Rollout and Rollback

Implement on the current ClaraOS feature branch without modifying the external Dreadnought checkout. Keep small reviewable commits: service contract, Rust adapter, consumer/config rename, launcher/setup, removal cleanup, then benchmark/report.

Before the final switch, preserve the current ClaraOS commit and benchmark artifacts as the rollback point. Rollback means checking out that prior ClaraOS revision; it is not a runtime fallback inside the migrated application. Do not delete the user's existing GGUF model files automatically.

## Decisions Left to the Builder

- Exact loopback port selection and internal Python queue primitives, provided they preserve the contract and bounds above.
- Whether the Python HTTP layer uses FastAPI/uvicorn or an equally maintained ASGI stack, provided it is locked and supports disconnect detection and SSE tests.
- Internal Rust module decomposition, following existing crate boundaries and keeping the engine adapter focused.
