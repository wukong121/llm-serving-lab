"""Minimal OpenAI-compatible streaming server with deterministic timing and fault injection.

Behaviour is selected by the `model` field:
  mock          – normal stream: TTFT then one token every TPOT, usage in the last chunk
  mock-nousage  – like mock, but no usage chunk (client must fall back and flag it)
  mock-500      – HTTP 500
  mock-drop     – closes the connection after a few tokens
  mock-empty    – 200 + [DONE] without any content
  mock-error    – sends an SSE error event mid-stream
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

TTFT_S = 0.05
TPOT_S = 0.005


class Abort(Exception):
    pass


def create_app() -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "mock", "object": "model"}]}

    @app.get("/metrics")
    async def metrics():
        from fastapi.responses import PlainTextResponse

        return PlainTextResponse(
            "# HELP vllm:num_requests_running x\n"
            'vllm:num_requests_running{model_name="mock"} 3.0\n'
            'vllm:e2e_request_latency_seconds_bucket{le="1.0"} 5.0\n'
            'DCGM_FI_PROF_DRAM_ACTIVE{gpu="0",UUID="GPU-x",modelName="H100"} 0.42\n'
        )

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        model = body["model"]
        n = int(body.get("max_tokens", 16))
        prompt_tokens = sum(len(m["content"].split()) for m in body["messages"])
        if model == "mock-500":
            return JSONResponse({"error": "injected"}, status_code=500)

        def chunk(delta: dict | None = None, finish=None, usage=None) -> bytes:
            msg: dict = {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": []
                if delta is None
                else [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            if usage:
                msg["usage"] = usage
            return f"data: {json.dumps(msg)}\n\n".encode()

        async def gen():
            yield chunk({"role": "assistant", "content": ""})
            if model == "mock-empty":
                yield b"data: [DONE]\n\n"
                return
            await asyncio.sleep(TTFT_S)
            for i in range(n):
                if i:
                    await asyncio.sleep(TPOT_S)
                if model == "mock-drop" and i == 3:
                    raise Abort()
                if model == "mock-error" and i == 3:
                    yield f"data: {json.dumps({'error': {'message': 'injected'}})}\n\n".encode()
                    return
                yield chunk({"content": f" tok{i}"}, "length" if i == n - 1 else None)
            if model != "mock-nousage":
                yield chunk(
                    None,
                    usage={
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": n,
                        "total_tokens": prompt_tokens + n,
                    },
                )
            yield b"data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


class MockServer:
    def __init__(self) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        cfg = uvicorn.Config(create_app(), host="127.0.0.1", port=self.port, log_level="critical")
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> MockServer:
        self.thread.start()
        while not self.server.started:
            time.sleep(0.01)
        return self

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)
