"""Load generators.

* closed  – fixed concurrency: N workers, each sends the next request as soon as its
            previous one finishes. Good for throughput-vs-latency curves.
* open    – fixed arrival rate: Poisson arrivals at `qps`, independent of completions.
            Closer to production traffic; used for goodput / capacity.
* session – agent workload: N concurrent sessions, turns inside a session are sequential.

Open and closed results must not be mixed in one comparison.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import numpy as np

from llmlab.client import ChatRequest, EndpointConfig, send_chat
from llmlab.records import RequestRecord
from llmlab.workloads import AgentSession


@dataclass
class LoopLag:
    """Samples event-loop scheduling lag. High lag = the client itself is a bottleneck."""

    interval_s: float = 0.01
    samples_ms: list[float] = field(default_factory=list)
    _task: asyncio.Task | None = None

    async def _run(self) -> None:
        while True:
            t = time.perf_counter()
            await asyncio.sleep(self.interval_s)
            self.samples_ms.append((time.perf_counter() - t - self.interval_s) * 1e3)

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> dict[str, float]:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        a = np.array(self.samples_ms or [0.0])
        return {
            "p50_ms": float(np.percentile(a, 50)),
            "p99_ms": float(np.percentile(a, 99)),
            "max_ms": float(a.max()),
            "n": len(self.samples_ms),
        }


def make_session(concurrency_hint: int) -> aiohttp.ClientSession:
    conn = aiohttp.TCPConnector(limit=0, ttl_dns_cache=300, force_close=False)
    return aiohttp.ClientSession(
        connector=conn, timeout=aiohttp.ClientTimeout(total=None), read_bufsize=2**18
    )


async def run_closed(
    http: aiohttp.ClientSession,
    ep: EndpointConfig,
    requests: Sequence[ChatRequest],
    concurrency: int,
    *,
    t0_ns: int,
    base: dict[str, Any],
    count_tokens: Callable[[str], int] | None = None,
) -> list[RequestRecord]:
    queue: asyncio.Queue[ChatRequest] = asyncio.Queue()
    for r in requests:
        queue.put_nowait(r)
    out: list[RequestRecord] = []
    base = {**base, "mode": "closed", "concurrency": concurrency}

    async def worker() -> None:
        while True:
            try:
                req = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            rec, _ = await send_chat(
                http, ep, req, t0_ns=t0_ns, record_base=base, count_tokens=count_tokens
            )
            out.append(rec)

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return out


async def run_open(
    http: aiohttp.ClientSession,
    ep: EndpointConfig,
    requests: Sequence[ChatRequest],
    qps: float,
    *,
    seed: int,
    t0_ns: int,
    base: dict[str, Any],
    count_tokens: Callable[[str], int] | None = None,
) -> list[RequestRecord]:
    rng = random.Random(seed)
    base = {**base, "mode": "open", "target_qps": qps}
    start = time.perf_counter_ns()
    schedule, t = [], 0.0
    for _ in requests:
        schedule.append(start + int(t * 1e9))
        t += rng.expovariate(qps)

    async def fire(req: ChatRequest, at_ns: int) -> RequestRecord:
        delay = (at_ns - time.perf_counter_ns()) / 1e9
        if delay > 0:
            await asyncio.sleep(delay)
        rec, _ = await send_chat(
            http,
            ep,
            req,
            t0_ns=t0_ns,
            record_base={**base, "t_scheduled_ns": at_ns - t0_ns},
            count_tokens=count_tokens,
        )
        return rec

    return list(
        await asyncio.gather(*(fire(r, s) for r, s in zip(requests, schedule, strict=True)))
    )


async def run_sessions(
    http: aiohttp.ClientSession,
    ep: EndpointConfig,
    sessions: Sequence[AgentSession],
    concurrency: int,
    *,
    t0_ns: int,
    base: dict[str, Any],
    count_tokens: Callable[[str], int] | None = None,
) -> list[RequestRecord]:
    queue: asyncio.Queue[AgentSession] = asyncio.Queue()
    for s in sessions:
        queue.put_nowait(s)
    out: list[RequestRecord] = []
    base = {**base, "mode": "session", "concurrency": concurrency}

    async def worker() -> None:
        while True:
            try:
                s = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            while not s.done:
                # templating a long history is CPU work; keep it off the event loop
                req = await asyncio.to_thread(s.next_request)
                rec, text = await send_chat(
                    http, ep, req, t0_ns=t0_ns, record_base=base, count_tokens=count_tokens
                )
                out.append(rec)
                if rec.status != "ok":
                    break  # a broken session is not continued with a fake reply
                s.observe_reply(text)
                if s.spec.think_time_s:
                    await asyncio.sleep(s.spec.think_time_s)

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return out
