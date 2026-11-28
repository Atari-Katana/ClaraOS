"""Contract tests for clara_minivllm HTTP/SSE server using a fake LLMEngine."""

from __future__ import annotations

import json
from collections import deque

import pytest
from fastapi.testclient import TestClient

from clara_minivllm.engine_worker import EngineWorker
from clara_minivllm.server import create_app
from myvllm.engine.sequence import SequenceStatus


class FakeTokenizer:
    chat_template = "fake"

    def __init__(self) -> None:
        self._vocab = {100: "Hello", 101: " ", 102: "Clara", 103: "!"}

    def apply_chat_template(
        self, messages, tokenize: bool = False, add_generation_prompt: bool = True, **kwargs
    ) -> str:
        joined = "|".join(f"{m['role']}:{m['content']}" for m in messages)
        return f"{joined}|assistant:" if add_generation_prompt else joined

    def encode(self, text: str) -> list[int]:
        # Deterministic 1 token per 4 chars (min 1)
        return list(range(1, max(1, len(text) // 4) + 1))

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._vocab.get(t, "?") for t in token_ids)


class FakeBlockManager:
    def __init__(self, total_blocks: int = 16, block_size: int = 256) -> None:
        self.block_size = block_size
        self.blocks = list(range(total_blocks))
        self.free_block_ids = deque(range(total_blocks))

    def deallocate(self, seq) -> None:
        for b in seq.block_table:
            if b not in self.free_block_ids:
                self.free_block_ids.append(b)
        seq.block_table.clear()


class FakeScheduler:
    def __init__(self) -> None:
        self.block_manager = FakeBlockManager()
        self.waiting = deque()
        self.running = deque()

    def is_finished(self) -> bool:
        return not self.waiting and not self.running

    def add_sequence(self, seq) -> None:
        self.waiting.append(seq)


class FakeEngine:
    def __init__(self, tokens_to_emit: list[int] | None = None) -> None:
        self.tokenizer = FakeTokenizer()
        self.scheduler = FakeScheduler()
        self._tokens = tokens_to_emit or [100, 101, 102, 103]
        self._progress: dict[int, int] = {}
        self.exited = False

    def add_prompt(self, prompt: str, sampling_params) -> None:
        pass

    def step(self):
        if self.scheduler.waiting:
            seq = self.scheduler.waiting.popleft()
            seq.status = SequenceStatus.RUNNING
            seq.block_table = [self.scheduler.block_manager.free_block_ids.popleft()]
            self.scheduler.running.append(seq)
            self._progress[seq.seq_id] = 0
            return [], len(seq), True

        finished = []
        for seq in list(self.scheduler.running):
            idx = self._progress[seq.seq_id]
            if idx < len(self._tokens) and seq.num_completion_tokens < seq.max_tokens:
                seq.append_token(self._tokens[idx])
                self._progress[seq.seq_id] = idx + 1
            if (
                self._progress[seq.seq_id] >= len(self._tokens)
                or seq.num_completion_tokens >= seq.max_tokens
            ):
                seq.status = SequenceStatus.FINISHED
                self.scheduler.block_manager.deallocate(seq)
                self.scheduler.running.remove(seq)
                finished.append((seq.seq_id, list(seq.completion_token_ids)))
        return finished, 1, False

    def exit(self) -> None:
        self.exited = True


@pytest.fixture()
def client():
    engine = FakeEngine()
    worker = EngineWorker(engine=engine, model_name="Qwen/Qwen3-0.6B", max_context_tokens=512)
    app = create_app(worker=worker)
    with TestClient(app) as c:
        yield c
    worker.shutdown()
    assert engine.exited


def test_health_and_telemetry(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["engine"] == "mini-vllm"
    assert data["target_model"] == "Qwen/Qwen3-0.6B"

    tel = client.get("/v1/minivllm/telemetry")
    assert tel.status_code == 200
    assert tel.json()["kv_free_pages"] == 16


def test_count_chat_tokens_and_context_limit(client: TestClient) -> None:
    resp = client.post(
        "/v1/minivllm/count-chat-tokens",
        json={"messages": [{"role": "user", "content": "Hello Clara"}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["prompt_tokens"] > 0
    assert body["max_context_tokens"] == 512

    too_big = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 512,
            "temperature": 0.0,
            "stream": False,
        },
    )
    assert too_big.status_code == 400


def test_non_streaming_completion_with_zero_temp(client: TestClient) -> None:
    resp = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["choices"][0]["message"]["content"] == "Hello Clara!"
    assert data["usage"]["completion_tokens"] == 4


def test_streaming_sse_completion(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 16,
            "temperature": 0.2,
            "stream": True,
        },
    ) as resp:
        assert resp.status_code == 200
        deltas = []
        last_tokens = 0
        saw_done = False
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line.removeprefix("data:").strip()
            if payload == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(payload)
            last_tokens = max(last_tokens, chunk["completion_tokens"])
            txt = chunk["choices"][0]["delta"]["content"]
            if txt:
                deltas.append(txt)

    assert saw_done
    assert "".join(deltas) == "Hello Clara!"
    assert last_tokens == 4


def test_streaming_aclose_cancels_sequence() -> None:
    import asyncio
    from types import SimpleNamespace

    from clara_minivllm.server import ChatCompletionsRequest, ChatMessageIn

    engine = FakeEngine(tokens_to_emit=[100, 101, 102, 103])
    worker = EngineWorker(engine=engine, model_name="Qwen/Qwen3-0.6B", max_context_tokens=512)
    app = create_app(worker=worker)

    cancelled: list[int] = []
    orig_cancel = worker.cancel

    def spy_cancel(seq_id: int) -> None:
        cancelled.append(seq_id)
        orig_cancel(seq_id)

    worker.cancel = spy_cancel  # type: ignore[method-assign]

    endpoint = next(
        route.endpoint
        for route in app.routes
        if getattr(route, "path", None) == "/v1/chat/completions"
    )

    class FakeRequest:
        def __init__(self) -> None:
            self.app = SimpleNamespace(state=SimpleNamespace(worker=worker))

        async def is_disconnected(self) -> bool:
            return False

    async def _run() -> None:
        body = ChatCompletionsRequest(
            messages=[ChatMessageIn(role="user", content="Hi")],
            max_tokens=16,
            temperature=0.2,
            stream=True,
        )
        resp = await endpoint(body, FakeRequest())
        first_chunk = await resp.body_iterator.__anext__()
        assert first_chunk.startswith("data: ")
        payload = json.loads(first_chunk.removeprefix("data:").strip())
        seq_id = int(payload["id"].removeprefix("chatcmpl-"))

        # Closing the async generator while suspended at `yield` raises GeneratorExit.
        await resp.body_iterator.aclose()
        assert cancelled == [seq_id]

    try:
        asyncio.run(_run())
    finally:
        worker.shutdown()
        assert engine.exited
