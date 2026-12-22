"""1 Hz telemetry during benchmark runs: DCGM exporter + engine /metrics.

Samples are kept in memory and flushed to Parquet after every unit (same atomic, resumable
scheme as the request records), in long format:
    t_unix, source ("dcgm" | "engine"), metric, gpu (UUID or ""), value
Analysis joins them to request windows via `t0_unix` + request timestamps.
"""

from __future__ import annotations

import asyncio
import re
import time

import aiohttp
import polars as pl

# keep gauges/counters, drop histogram internals
_SKIP = ("_bucket", "_created", "_sum", "_count")
_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN|Inf)")
_UUID = re.compile(r'UUID="([^"]+)"')
ENGINE_PREFIXES = ("vllm:", "sglang:", "trtllm", "tensorrt_llm")


def parse_prom(text: str, source: str, t: float, prefixes: tuple[str, ...] | None = None):
    rows = []
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        m = _LINE.match(line)
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", m.group(3)
        if name.endswith(_SKIP) or (prefixes and not name.startswith(prefixes)):
            continue
        try:
            v = float(val)
        except ValueError:
            continue
        u = _UUID.search(labels)
        rows.append((t, source, name, u.group(1) if u else "", v))
    return rows


class Telemetry:
    def __init__(self, dcgm_url: str | None, engine_url: str | None, interval_s: float = 1.0):
        self.dcgm_url, self.engine_url, self.interval_s = dcgm_url, engine_url, interval_s
        self.rows: list[tuple] = []
        self.errors = 0
        self._task: asyncio.Task | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.dcgm_url or self.engine_url)

    async def _scrape(self, http: aiohttp.ClientSession, url: str, source: str, prefixes):
        try:
            async with http.get(url, timeout=aiohttp.ClientTimeout(total=0.8)) as r:
                if r.status == 200:
                    self.rows.extend(parse_prom(await r.text(), source, time.time(), prefixes))
                    return
        except (aiohttp.ClientError, TimeoutError):
            pass
        self.errors += 1

    async def _run(self) -> None:
        async with aiohttp.ClientSession() as http:
            nxt = time.monotonic()
            while True:
                jobs = []
                if self.dcgm_url:
                    jobs.append(self._scrape(http, self.dcgm_url, "dcgm", ("DCGM_FI_",)))
                if self.engine_url:
                    jobs.append(self._scrape(http, self.engine_url, "engine", ENGINE_PREFIXES))
                await asyncio.gather(*jobs)
                nxt += self.interval_s
                await asyncio.sleep(max(0.0, nxt - time.monotonic()))

    def start(self) -> None:
        if self.enabled:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    def drain(self) -> pl.DataFrame | None:
        if not self.rows:
            return None
        rows, self.rows = self.rows, []
        return pl.DataFrame(
            rows, schema=["t_unix", "source", "metric", "gpu", "value"], orient="row"
        )
