"""FastAPI/Uvicorn HTTP and SSE server for Clara OS mini-vLLM."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from clara_minivllm.engine_worker import EngineWorker


class ChatMessageIn(BaseModel):
    role: str
    content: str


class CountChatTokensRequest(BaseModel):
    messages: list[ChatMessageIn]


class ChatCompletionsRequest(BaseModel):
    model: str = "default"
    messages: list[ChatMessageIn]
    max_tokens: int = Field(default=128, ge=1)
    temperature: float = 0.0
    stop_token_ids: list[int] = Field(default_factory=list)
    stream: bool = False


def create_app(worker: EngineWorker | None = None) -> FastAPI:
    """Create FastAPI app wrapping an EngineWorker (or initializing one from env on startup)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if worker is not None:
            app.state.worker = worker
            yield
        else:
            model = os.environ.get("MINIVLLM_MODEL", "Qwen/Qwen3-0.6B")
            max_ctx_raw = os.environ.get("MINIVLLM_MAX_CTX", "4096")
            try:
                max_ctx = int(max_ctx_raw)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid MINIVLLM_MAX_CTX={max_ctx_raw!r}: must be an integer"
                ) from exc
            gpu_util_raw = os.environ.get("MINIVLLM_GPU_MEM_UTIL", "0.75")
            try:
                gpu_util = float(gpu_util_raw)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid MINIVLLM_GPU_MEM_UTIL={gpu_util_raw!r}: must be a float"
                ) from exc
            eager = os.environ.get("MINIVLLM_ENFORCE_EAGER", "1") != "0"
            created = EngineWorker.from_model(
                model_name_or_path=model,
                max_context_tokens=max_ctx,
                gpu_memory_utilization=gpu_util,
                enforce_eager=eager,
            )
            app.state.worker = created
            try:
                yield
            finally:
                created.shutdown()

    app = FastAPI(title="ClaraOS mini-vLLM Service", lifespan=lifespan)

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        w: EngineWorker = request.app.state.worker
        return {
            "status": "ok",
            "engine": "mini-vllm",
            "target_model": w.model_name,
            "draft_model": None,
            "speculation_status": None,
        }

    @app.get("/v1/minivllm/telemetry")
    async def telemetry(request: Request) -> dict[str, Any]:
        w: EngineWorker = request.app.state.worker
        return await asyncio.to_thread(w.telemetry)

    @app.post("/v1/minivllm/count-chat-tokens")
    async def count_chat_tokens(
        body: CountChatTokensRequest, request: Request
    ) -> dict[str, int]:
        w: EngineWorker = request.app.state.worker
        msgs = [m.model_dump() for m in body.messages]
        prompt_tokens, _ = await asyncio.to_thread(w.count_chat_tokens, msgs)
        return {
            "prompt_tokens": prompt_tokens,
            "max_context_tokens": w.max_context_tokens,
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionsRequest, request: Request
    ) -> Any:
        w: EngineWorker = request.app.state.worker
        loop = asyncio.get_running_loop()
        msgs = [m.model_dump() for m in body.messages]
        try:
            active = await asyncio.to_thread(
                w.submit,
                messages=msgs,
                max_tokens=body.max_tokens,
                temperature=body.temperature,
                loop=loop,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        if not body.stream:
            full_text = []
            completion_tokens = 0
            finish_reason = "stop"
            try:
                while True:
                    if await request.is_disconnected():
                        await asyncio.to_thread(w.cancel, active.seq_id)
                        raise HTTPException(status_code=499, detail="Client disconnected")
                    try:
                        item = await asyncio.wait_for(active.queue.get(), timeout=0.25)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            await asyncio.to_thread(w.cancel, active.seq_id)
                            raise HTTPException(status_code=499, detail="Client disconnected")
                        continue
                    if item is None:
                        break
                    if "error" in item:
                        raise HTTPException(status_code=500, detail=item["error"])
                    if item.get("delta"):
                        full_text.append(item["delta"])
                    completion_tokens = int(item.get("completion_tokens", completion_tokens))
                    if item.get("finish_reason") is not None:
                        finish_reason = item["finish_reason"]
            except asyncio.CancelledError:
                await asyncio.to_thread(w.cancel, active.seq_id)
                raise

            content = "".join(full_text)
            return JSONResponse(
                {
                    "id": f"chatcmpl-{active.seq_id}",
                    "object": "chat.completion",
                    "model": w.model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": active.prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": active.prompt_tokens + completion_tokens,
                    },
                }
            )

        async def event_stream():
            finished = False
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        item = await asyncio.wait_for(active.queue.get(), timeout=0.25)
                    except asyncio.TimeoutError:
                        continue
                    if item is None:
                        finished = True
                        yield "data: [DONE]\n\n"
                        break
                    if "error" in item:
                        finished = True
                        err_payload = json.dumps({"error": {"message": item["error"]}})
                        yield f"data: {err_payload}\n\n"
                        break
                    chunk = {
                        "id": f"chatcmpl-{active.seq_id}",
                        "object": "chat.completion.chunk",
                        "model": w.model_name,
                        "completion_tokens": int(item.get("completion_tokens", 0)),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": item.get("delta", "")},
                                "finish_reason": item.get("finish_reason"),
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
            finally:
                if not finished:
                    await asyncio.to_thread(w.cancel, active.seq_id)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


def main() -> None:
    import uvicorn

    bind = os.environ.get("MINIVLLM_BIND", "127.0.0.1:8080")
    if ":" in bind:
        host, _, port_str = bind.rpartition(":")
        host = host or "127.0.0.1"
    else:
        host = bind or "127.0.0.1"
        port_str = ""
    try:
        port = int(port_str) if port_str else 8080
    except ValueError as exc:
        raise ValueError(
            f"Invalid port in MINIVLLM_BIND={bind!r}: {port_str!r} is not a valid integer"
        ) from exc

    uvicorn.run(
        create_app(),
        host=host,
        port=port,
        log_level=os.environ.get("MINIVLLM_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()
