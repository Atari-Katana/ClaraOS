"""Engine worker driving myvllm.engine.llm_engine.LLMEngine with incremental streaming."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger("clara_minivllm")


@dataclass
class ActiveRequest:
    seq_id: int
    prompt_tokens: int
    max_tokens: int
    queue: asyncio.Queue[dict[str, Any] | None]
    loop: asyncio.AbstractEventLoop
    emitted_text: str = ""
    last_token_count: int = 0
    cancelled: bool = False
    finished: bool = False


class EngineBackend(Protocol):
    tokenizer: Any
    scheduler: Any

    def add_prompt(self, prompt: str, sampling_params: Any) -> Any: ...
    def step(self) -> tuple[list[tuple[int, list[int]]], int, bool]: ...
    def exit(self) -> None: ...


def build_myvllm_config(
    model_name_or_path: str,
    max_context_tokens: int,
    gpu_memory_utilization: float = 0.75,
    enforce_eager: bool = True,
) -> dict[str, Any]:
    """Build the config dictionary expected by myvllm.engine.llm_engine.LLMEngine."""
    from transformers import AutoConfig

    hf_cfg = AutoConfig.from_pretrained(model_name_or_path)
    num_heads = int(getattr(hf_cfg, "num_attention_heads", 16))
    hidden_size = int(getattr(hf_cfg, "hidden_size", 1024))
    head_dim = int(getattr(hf_cfg, "head_dim", None) or (hidden_size // max(1, num_heads)))
    eos_token_id = getattr(hf_cfg, "eos_token_id", 151645)
    if isinstance(eos_token_id, list):
        eos_token_id = int(eos_token_id[0]) if eos_token_id else 151645
    elif eos_token_id is None:
        eos_token_id = 151645

    block_size = 256
    # Ensure enough KV blocks for max_context_tokens + concurrency headroom
    min_blocks = max(64, (max_context_tokens // block_size + 2) * 4)

    return {
        "max_num_seqs": 8,
        "max_num_sequences": 8,
        "max_num_batched_tokens": max(1024, max_context_tokens),
        "max_cached_blocks": min_blocks,
        "block_size": block_size,
        "world_size": 1,
        "model_name_or_path": model_name_or_path,
        "enforce_eager": enforce_eager,
        "vocab_size": int(getattr(hf_cfg, "vocab_size", 151936)),
        "hidden_size": hidden_size,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "num_kv_heads": int(getattr(hf_cfg, "num_key_value_heads", 8)),
        "intermediate_size": int(getattr(hf_cfg, "intermediate_size", 3072)),
        "num_layers": int(getattr(hf_cfg, "num_hidden_layers", 28)),
        "tie_word_embeddings": bool(getattr(hf_cfg, "tie_word_embeddings", True)),
        "base": float(getattr(hf_cfg, "rope_theta", 1000000.0)),
        "rms_norm_epsilon": float(getattr(hf_cfg, "rms_norm_eps", 1e-6)),
        "qkv_bias": bool(getattr(hf_cfg, "attention_bias", False)),
        "scale": 1,
        "max_position": int(getattr(hf_cfg, "max_position_embeddings", 32768)),
        "ffn_bias": bool(getattr(hf_cfg, "mlp_bias", False)),
        "max_num_batch_tokens": max(4096, max_context_tokens),
        "max_model_length": max_context_tokens,
        "gpu_memory_utilization": gpu_memory_utilization,
        "eos": int(eos_token_id),
        "num_qo_heads": num_heads,
        "has_attn_bias": bool(getattr(hf_cfg, "attention_bias", False)),
        "rope_base": float(getattr(hf_cfg, "rope_theta", 500000.0)),
        "max_position_embeddings": int(getattr(hf_cfg, "max_position_embeddings", 32768)),
    }


def apply_chat_template(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Serialize chat messages using the model's tokenizer chat template."""
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    parts = [f"{m['role']}: {m['content']}" for m in messages]
    parts.append("assistant:")
    return "\n".join(parts)


MAX_ACTIVE_REQUESTS = 256


class EngineWorker:
    """Thread-safe driver for LLMEngine supporting concurrent async SSE streaming and cancellation."""

    def __init__(
        self,
        engine: EngineBackend,
        model_name: str,
        max_context_tokens: int,
        max_active_requests: int = MAX_ACTIVE_REQUESTS,
    ) -> None:
        self.engine = engine
        self.model_name = model_name
        self.max_context_tokens = max_context_tokens
        self.max_active_requests = max_active_requests
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop = threading.Event()
        self._active: dict[int, ActiveRequest] = {}
        self._thread = threading.Thread(target=self._run_loop, name="minivllm-step", daemon=True)
        self._thread.start()

    @classmethod
    def from_model(
        cls,
        model_name_or_path: str,
        max_context_tokens: int = 4096,
        gpu_memory_utilization: float = 0.75,
        enforce_eager: bool = True,
    ) -> EngineWorker:
        from myvllm.engine.llm_engine import LLMEngine

        cfg = build_myvllm_config(
            model_name_or_path=model_name_or_path,
            max_context_tokens=max_context_tokens,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
        )
        engine = LLMEngine(config=cfg)
        return cls(
            engine=engine,
            model_name=model_name_or_path,
            max_context_tokens=max_context_tokens,
        )

    def count_chat_tokens(self, messages: list[dict[str, str]]) -> tuple[int, str]:
        prompt_text = apply_chat_template(self.engine.tokenizer, messages)
        token_ids = self.engine.tokenizer.encode(prompt_text)
        return len(token_ids), prompt_text

    def submit(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        loop: asyncio.AbstractEventLoop,
    ) -> ActiveRequest:
        from myvllm.engine.sequence import Sequence
        from myvllm.sampling_parameters import SamplingParams

        prompt_text = apply_chat_template(self.engine.tokenizer, messages)
        token_ids = self.engine.tokenizer.encode(prompt_text)
        prompt_tokens = len(token_ids)
        if prompt_tokens + max_tokens > self.max_context_tokens:
            raise ValueError(
                f"Context limit exceeded: prompt ({prompt_tokens}) + max_tokens ({max_tokens}) "
                f"> max_context_tokens ({self.max_context_tokens})"
            )

        # myvllm SamplingParams forbids temperature <= 1e-10; clamp near-zero to 1e-5
        import math

        temp_val = float(temperature)
        if not math.isfinite(temp_val) or temp_val < 0.0:
            raise ValueError(f"Invalid temperature: {temperature}")
        safe_temp = max(temp_val, 1e-5)
        sampling = SamplingParams(
            temperature=safe_temp,
            max_tokens=max_tokens,
            max_model_length=self.max_context_tokens,
        )

        block_size = self.engine.scheduler.block_manager.block_size
        seq = Sequence(token_ids=token_ids, block_size=block_size, sampling_params=sampling)
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        req = ActiveRequest(
            seq_id=seq.seq_id,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            queue=queue,
            loop=loop,
        )

        with self._lock:
            if len(self._active) >= self.max_active_requests:
                raise RuntimeError(
                    f"Too many active requests ({len(self._active)} >= {self.max_active_requests})"
                )
            self._active[seq.seq_id] = req
            self.engine.scheduler.add_sequence(seq)
        self._wakeup.set()
        return req

    def cancel(self, seq_id: int) -> None:
        from myvllm.engine.sequence import SequenceStatus

        with self._lock:
            req = self._active.get(seq_id)
            if req is not None:
                req.cancelled = True
            sched = self.engine.scheduler
            for q in (sched.waiting, sched.running):
                for seq in list(q):
                    if seq.seq_id == seq_id:
                        q.remove(seq)
                        if seq.block_table:
                            sched.block_manager.deallocate(seq)
                        seq.status = SequenceStatus.FINISHED
            self._active.pop(seq_id, None)

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            sched = self.engine.scheduler
            bm = sched.block_manager
            total_blocks = max(len(bm.blocks), 1)
            free_blocks = len(bm.free_block_ids)
            used_blocks = total_blocks - free_blocks
            return {
                "in_flight_requests": len(sched.waiting) + len(sched.running),
                "kv_free_pages": free_blocks,
                "kv_utilization_ratio": round(used_blocks / total_blocks, 4),
                "radix_cached_pages": 0,
                "radix_hit_rate": 0.0,
                "speculative_mean_tokens_per_step": 1.0,
            }

    def shutdown(self) -> None:
        self._stop.set()
        self._wakeup.set()
        self._thread.join(timeout=5.0)
        with self._lock:
            try:
                self.engine.exit()
            except Exception:
                logger.exception("Error while exiting LLMEngine")

    def _emit(self, req: ActiveRequest, payload: dict[str, Any] | None) -> None:
        if not req.loop.is_closed():
            try:
                req.loop.call_soon_threadsafe(req.queue.put_nowait, payload)
            except RuntimeError:
                pass

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                has_work = not self.engine.scheduler.is_finished()
            if not has_work:
                self._wakeup.wait(timeout=0.05)
                self._wakeup.clear()
                continue

            with self._lock:
                if self.engine.scheduler.is_finished():
                    continue
                try:
                    finished_outputs, _num_tokens, _is_prefill = self.engine.step()
                except Exception as exc:
                    logger.exception("LLMEngine step failed")
                    from myvllm.engine.sequence import SequenceStatus

                    sched = self.engine.scheduler
                    for q in (sched.waiting, sched.running):
                        for seq in list(q):
                            if getattr(seq, "block_table", None):
                                sched.block_manager.deallocate(seq)
                            seq.status = SequenceStatus.FINISHED
                        q.clear()
                    for seq_id, req in list(self._active.items()):
                        self._emit(req, {"error": str(exc)})
                        self._emit(req, None)
                        self._active.pop(seq_id, None)
                    continue

                finished_map = dict(finished_outputs)
                # Emit incremental text for running sequences
                for seq in list(self.engine.scheduler.running):
                    req = self._active.get(seq.seq_id)
                    if req is None or req.cancelled:
                        continue
                    comp_ids = seq.completion_token_ids
                    if len(comp_ids) > req.last_token_count:
                        decoded = self.engine.tokenizer.decode(
                            comp_ids, skip_special_tokens=True
                        )
                        # Guard against incomplete UTF-8 replacement chars at end of decode
                        if decoded.endswith("\ufffd"):
                            continue
                        delta_text = decoded[len(req.emitted_text) :]
                        req.emitted_text = decoded
                        req.last_token_count = len(comp_ids)
                        if delta_text:
                            self._emit(
                                req,
                                {
                                    "delta": delta_text,
                                    "completion_tokens": len(comp_ids),
                                    "finish_reason": None,
                                },
                            )

                # Handle sequences that finished in this step
                for seq_id, comp_ids in finished_map.items():
                    req = self._active.pop(seq_id, None)
                    if req is None or req.cancelled:
                        continue
                    decoded = self.engine.tokenizer.decode(comp_ids, skip_special_tokens=True)
                    delta_text = decoded[len(req.emitted_text) :]
                    req.emitted_text = decoded
                    req.last_token_count = len(comp_ids)
                    req.finished = True
                    finish_reason = "length" if len(comp_ids) >= req.max_tokens else "stop"
                    self._emit(
                        req,
                        {
                            "delta": delta_text,
                            "completion_tokens": len(comp_ids),
                            "finish_reason": finish_reason,
                            "prompt_tokens": req.prompt_tokens,
                        },
                    )
                    self._emit(req, None)
