"""Benchmark run orchestration: load points × rounds, warm-up, persistence."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Literal

import aiohttp
import polars as pl
from pydantic import BaseModel
from rich.console import Console

from llmlab.client import EndpointConfig
from llmlab.loadgen import LoopLag, make_session, run_closed, run_open, run_sessions
from llmlab.manifest import build_manifest, container_info
from llmlab.metrics import SLO, summarize
from llmlab.prompts import Tokenizer
from llmlab.records import RequestRecord
from llmlab.workloads import AgentSpec, load_workload, make_requests, make_sessions

console = Console()
REPO = Path(__file__).resolve().parents[2]


class RunConfig(BaseModel):
    run_id: str
    out_dir: Path
    endpoint: EndpointConfig
    tokenizer: str
    tokenizer_revision: str | None = None
    workload_path: Path
    mode: Literal["closed", "open"] = "closed"
    concurrency: list[int] = [1]
    qps: list[float] = []
    rounds: int = 3
    requests_per_round: int | None = None  # default: max(64, 8 × concurrency) / 60 s × qps
    sessions_per_round: int | None = None  # agent workload; default 2 × concurrency
    warmup: int | None = None  # requests (or sessions) per load point; default = concurrency
    seed: int = 0
    reset_cache_url: str | None = None  # POSTed before every round (e.g. /reset_prefix_cache)
    container: str | None = None  # docker container name of the server, for the manifest
    slo: SLO = SLO()

    model_config = {"arbitrary_types_allowed": True}


async def _wait_ready(http: aiohttp.ClientSession, base_url: str, timeout_s: float = 900) -> dict:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            async with http.get(base_url.rstrip("/") + "/v1/models") as r:
                if r.status == 200:
                    return await r.json()
        except aiohttp.ClientError:
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(f"server at {base_url} not ready after {timeout_s}s")
        await asyncio.sleep(2)


async def _reset_cache(http: aiohttp.ClientSession, url: str | None) -> None:
    if url:
        async with http.post(url) as r:
            if r.status >= 300:
                raise RuntimeError(f"cache reset failed: {r.status} {await r.text()}")


async def run(cfg: RunConfig) -> Path:
    out = cfg.out_dir / cfg.run_id
    if out.exists():
        raise FileExistsError(f"{out} exists; raw results are never overwritten")
    out.mkdir(parents=True)

    spec = load_workload(cfg.workload_path)
    tok = Tokenizer(cfg.tokenizer, cfg.tokenizer_revision, cfg.endpoint.disable_thinking)
    ep = cfg.endpoint
    points: list[tuple[int | None, float | None]] = (
        [(c, None) for c in cfg.concurrency]
        if cfg.mode == "closed"
        else [(None, q) for q in cfg.qps]
    )
    if isinstance(spec, AgentSpec) and cfg.mode != "closed":
        raise ValueError("agent workload currently supports closed (concurrent sessions) only")

    records: list[RequestRecord] = []
    lag = LoopLag()
    run_start_unix = time.time()
    t0 = time.perf_counter_ns()

    async with make_session(max(cfg.concurrency or [1])) as http:
        models = await _wait_ready(http, ep.base_url)
        manifest = build_manifest(
            REPO,
            run_id=cfg.run_id,
            config=json.loads(cfg.model_dump_json()),
            workload=spec.model_dump(),
            server_models=models,
            container=container_info(cfg.container) if cfg.container else None,
            run_start_unix=run_start_unix,
        )
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
        lag.start()

        for pi, (conc, qps) in enumerate(points):
            label = f"c={conc}" if conc else f"qps={qps}"
            for rnd in range(-1, cfg.rounds):  # round -1 = warm-up
                phase = "warmup" if rnd < 0 else "measure"
                seed = cfg.seed * 7919 + pi * 104_729 + rnd + 1
                base = {"run_id": cfg.run_id, "phase": phase, "round": rnd}
                await _reset_cache(http, cfg.reset_cache_url)

                if isinstance(spec, AgentSpec):
                    c = conc or 1
                    n = (cfg.warmup or c) if rnd < 0 else (cfg.sessions_per_round or 2 * c)
                    sess = await asyncio.to_thread(
                        make_sessions, spec, tok, n, cfg.seed, f"p{pi}r{rnd + 1}s"
                    )
                    recs = await run_sessions(
                        http, ep, sess, c, t0_ns=t0, base=base, count_tokens=tok.count_text
                    )
                else:
                    n = max(64, 8 * conc) if conc else max(64, int(60 * (qps or 1)))
                    n = cfg.requests_per_round or n
                    if rnd < 0:
                        n = cfg.warmup or (conc or max(4, int(qps or 1)))
                    reqs = await asyncio.to_thread(
                        make_requests, spec, tok, n, seed, f"p{pi}r{rnd + 1}-"
                    )
                    if conc:
                        recs = await run_closed(
                            http, ep, reqs, conc, t0_ns=t0, base=base, count_tokens=tok.count_text
                        )
                    else:
                        recs = await run_open(
                            http,
                            ep,
                            reqs,
                            qps,
                            seed=seed,
                            t0_ns=t0,
                            base=base,
                            count_tokens=tok.count_text,
                        )
                records.extend(recs)
                n_ok = sum(r.status == "ok" for r in recs)
                console.print(f"[{cfg.run_id}] {label} {phase} r{rnd}: {n_ok}/{len(recs)} ok")

        lag_stats = await lag.stop()

    df = pl.DataFrame([r.model_dump(mode="json") for r in records])
    df.write_parquet(out / "requests.parquet")
    summary = summarize(df, cfg.slo)
    summary.write_csv(out / "summary.csv")
    (out / "client_health.json").write_text(json.dumps({"event_loop_lag": lag_stats}, indent=2))
    if lag_stats["p99_ms"] > 10:
        console.print(
            f"[yellow]WARNING: client event-loop lag p99={lag_stats['p99_ms']:.1f} ms; "
            "client may be a bottleneck[/yellow]"
        )
    return out
