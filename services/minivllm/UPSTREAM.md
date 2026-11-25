# Upstream MinivLLM Provenance

- **Repository:** https://github.com/Wenyueh/MinivLLM
- **Commit:** `00db3b477f33be1de91400483ae7d210c4d61868`
- **Package:** `src/myvllm` (Apache-2.0, see `LICENSE.myvllm`)

## Local Clara OS Adaptations
- `clara_minivllm/` provides the FastAPI/Uvicorn HTTP + SSE server, chat-template token counting, incremental UTF-8-safe streaming, cancellation, and KV block telemetry on top of `myvllm.engine.llm_engine.LLMEngine`.
- `myvllm/engine/model_runner.py` supports configurable `MINIVLLM_MASTER_PORT` for `torch.distributed` initialization (preventing port 12345 collisions) and `AutoConfig`-based Qwen3/Llama parameter resolution in addition to the upstream `Qwen3-0.6B` / `Llama-3.2-1B-Instruct` presets.
