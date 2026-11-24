"""Streaming client for OpenAI-compatible `/v1/chat/completions`.

Measurement rules:
* TTFT = first SSE chunk carrying non-empty `content` or `reasoning_content`.
* If no token is ever observed, TTFT stays None and status != OK. Nothing is estimated.
* Chunk arrival times are kept, but a chunk is NOT assumed to be one token.
* Output token count comes from `usage.completion_tokens` (requested with
  `stream_options.include_usage`); a local re-count is used only as a flagged fallback.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import aiohttp

from llmlab.records import OutputTokenSource, RequestRecord, Status


@dataclass
class ChatRequest:
    request_id: str
    messages: list[dict[str, str]]
    max_tokens: int
    input_tokens_client: int
    session_id: str | None = None
    turn: int | None = None


@dataclass
class EndpointConfig:
    base_url: str  # e.g. http://localhost:8000
    model: str
    timeout_s: float = 600.0
    ignore_eos: bool = True
    disable_thinking: bool = True  # Qwen3: chat_template_kwargs.enable_thinking=False
    seed: int = 0
    extra_body: dict[str, Any] | None = None

    @property
    def url(self) -> str:
        return self.base_url.rstrip("/") + "/v1/chat/completions"


def build_payload(ep: EndpointConfig, req: ChatRequest) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": ep.model,
        "messages": req.messages,
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "seed": ep.seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ep.ignore_eos:
        body["ignore_eos"] = True
    if ep.disable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if ep.extra_body:
        body.update(ep.extra_body)
    return body


async def send_chat(
    session: aiohttp.ClientSession,
    ep: EndpointConfig,
    req: ChatRequest,
    *,
    t0_ns: int,
    record_base: dict[str, Any],
    count_tokens: Callable[[str], int] | None = None,
) -> tuple[RequestRecord, str]:
    """Send one streaming request. Returns the finalized record and the generated text."""
    t_send = time.perf_counter_ns()
    rec: dict[str, Any] = dict(
        record_base,
        request_id=req.request_id,
        session_id=req.session_id,
        turn=req.turn,
        t_send_ns=t_send - t0_ns,
        input_tokens_client=req.input_tokens_client,
        max_tokens=req.max_tokens,
    )
    chunks: list[int] = []
    text_parts: list[str] = []
    first: int | None = None
    usage: dict[str, Any] | None = None
    finish: str | None = None
    status = Status.OK
    http_status: int | None = None
    error: str | None = None

    try:
        async with session.post(
            ep.url,
            json=build_payload(ep, req),
            timeout=aiohttp.ClientTimeout(total=ep.timeout_s),
        ) as resp:
            http_status = resp.status
            if resp.status != 200:
                status = Status.HTTP_ERROR
                error = (await resp.text())[:500]
            else:
                async for raw in resp.content:
                    line = raw.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    now = time.perf_counter_ns()
                    msg = json.loads(data)
                    if "error" in msg:
                        status = Status.STREAM_ERROR
                        error = json.dumps(msg["error"])[:500]
                        break
                    if msg.get("usage"):
                        usage = msg["usage"]
                    for ch in msg.get("choices") or []:
                        delta = ch.get("delta") or {}
                        piece = (delta.get("content") or "") + (
                            delta.get("reasoning_content") or ""
                        )
                        if piece:
                            if first is None:
                                first = now
                            chunks.append(now - t0_ns)
                            text_parts.append(piece)
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
    except TimeoutError:
        status, error = Status.TIMEOUT, f"timeout after {ep.timeout_s}s"
    except (aiohttp.ClientError, json.JSONDecodeError, asyncio.IncompleteReadError) as e:
        status, error = Status.STREAM_ERROR, f"{type(e).__name__}: {e}"[:500]

    t_end = time.perf_counter_ns()
    text = "".join(text_parts)

    if status == Status.OK and first is None:
        status, error = Status.NO_TOKENS, "stream ended without any output token"

    out_tokens: int | None = None
    src = OutputTokenSource.NONE
    if usage and usage.get("completion_tokens") is not None:
        out_tokens, src = int(usage["completion_tokens"]), OutputTokenSource.USAGE
    elif status == Status.OK and count_tokens is not None:
        out_tokens, src = count_tokens(text), OutputTokenSource.TOKENIZER

    cached = None
    if usage and isinstance(usage.get("prompt_tokens_details"), dict):
        cached = usage["prompt_tokens_details"].get("cached_tokens")

    record = RequestRecord(
        **rec,
        t_first_token_ns=None if first is None else first - t0_ns,
        t_end_ns=t_end - t0_ns,
        chunk_times_ns=chunks,
        input_tokens_server=(usage or {}).get("prompt_tokens"),
        cached_tokens_server=cached,
        output_tokens=out_tokens,
        output_token_source=src,
        status=status,
        http_status=http_status,
        error=error,
        finish_reason=finish,
    ).finalize()
    return record, text
