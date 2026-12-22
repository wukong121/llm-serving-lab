"""Benchmark run orchestration — resumable.

A run is a list of *units*: (load point, round). Round -1 is the warm-up of a load point.
Every completed measurement unit is written atomically to `units/<key>.parquet`; an
interrupted run (Ctrl-C, SIGTERM, VM deallocation, deadline) loses at most the unit in
flight. Re-running with the same run_id and `resume=True` skips completed units.

Safety checks on resume:
* the run config hash must match (same workload, load points, rounds, seeds …);
* the server image digest must match the one recorded by the first session.
Warm-up is repeated in every session before the first measured round of a load point,
because the server may have been restarted; warm-up records are kept per session and are
excluded from statistics.

Each session has its own monotonic t0; `t0_unix` in every record maps timestamps to wall
time for alignment with DCGM/Prometheus.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import zlib
from collections.abc import Awaitable, Callable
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
from llmlab.telemetry import Telemetry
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
    requests_per_round: int | None = None  # fixed override; otherwise see min_requests / waves
    min_requests: int = 64  # closed loop: n = max(min_requests, waves × concurrency)
    waves: int = 8
    sessions_per_round: int | None = None  # agent workload; default 2 × concurrency
    warmup: int | None = None  # requests (or sessions) per load point; default = concurrency
    seed: int = 0
    reset_cache_url: str | None = None  # POSTed before every round (e.g. /reset_prefix_cache)
    container: str | None = None  # docker container name of the server, for the manifest
    slo: SLO = SLO()
    # telemetry (does not change what is measured → excluded from the fingerprint)
    dcgm_metrics_url: str | None = None  # e.g. http://<dcgm-exporter>:9400/metrics
    engine_metrics: bool = False  # scrape <base_url>/metrics at 1 Hz

    model_config = {"arbitrary_types_allowed": True}

    def fingerprint(self) -> str:
        """Hash of everything that determines *what* is measured (not where it is written)."""
        d = json.loads(
            self.model_dump_json(
                exclude={"out_dir", "container", "slo", "dcgm_metrics_url", "engine_metrics"}
            )
        )
        d["workload"] = load_workload(self.workload_path).model_dump()
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    def points(self) -> list[tuple[int | None, float | None]]:
        if self.mode == "closed":
            return [(c, None) for c in self.concurrency]
        return [(None, q) for q in self.qps]


class RunInterrupted(Exception):
    """Raised when the run stopped early (deadline / stop request); state is saved."""


def unit_key(pi: int, conc: int | None, qps: float | None, rnd: int) -> str:
    label = f"c{conc}" if conc else f"qps{qps:g}"
    return f"p{pi:02d}_{label}_" + ("warmup" if rnd < 0 else f"r{rnd}")


def _fsync_dir(d: Path) -> None:
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_parquet(df: pl.DataFrame, path: Path) -> None:
    """Write → fsync file → rename → fsync directory: survives power loss at any point
    (either the old state or the complete new file is visible, never a torn file)."""
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    tmp.replace(path)
    _fsync_dir(path.parent)


def _atomic_write_json(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(obj, indent=2, default=str))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    _fsync_dir(path.parent)


def _unit_ok(p: Path) -> bool:
    try:
        return pl.scan_parquet(p).select(pl.len()).collect().item() > 0
    except Exception:
        return False


def _quarantine_bad_units(units_dir: Path) -> list[str]:
    """Move unreadable unit files aside so they are re-measured; leftover *.tmp are ignored."""
    bad = []
    for p in sorted(units_dir.glob("*.parquet")):
        if not _unit_ok(p):
            p.replace(p.with_suffix(f".corrupt-{int(time.time())}"))
            bad.append(p.stem)
    return bad


def _read_state(out: Path) -> dict | None:
    try:
        return json.loads((out / "state.json").read_text())
    except (OSError, ValueError):
        return None


def run_status(out: Path) -> dict:
    """Completed / pending units of a run directory (no server needed)."""
    state = _read_state(out) or {}
    done = {p.stem for p in (out / "units").glob("*.parquet") if "warmup" not in p.stem}
    return {
        "run_id": out.name,
        "complete": state.get("complete", False),
        "done_units": len(done),
        "total_units": state.get("total_units"),
        "sessions": len(state.get("sessions", [])),
    }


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


def _image_id(container: dict | None) -> str | None:
    return (container or {}).get("image_id")


async def run(
    cfg: RunConfig,
    *,
    resume: bool = False,
    should_stop: Callable[[], bool] | None = None,
    before_round: Callable[[], Awaitable[None]] | None = None,
    guard: Callable[[], Awaitable[None]] | None = None,
) -> Path:
    """Run (or resume) a benchmark. Raises RunInterrupted if stopped before completion."""
    out = cfg.out_dir / cfg.run_id
    units_dir = out / "units"
    fp = cfg.fingerprint()
    points = cfg.points()
    all_units = [
        unit_key(pi, c, q, r) for pi, (c, q) in enumerate(points) for r in range(cfg.rounds)
    ]

    if out.exists():
        if not resume:
            raise FileExistsError(f"{out} exists; pass resume=True (--resume) to continue it")
        state = _read_state(out)
        if state is None:  # torn/missing state.json after a crash: rebuild from what is on disk
            try:
                prev_fp = json.loads((out / "manifest.json").read_text())["fingerprint"]
            except (OSError, ValueError, KeyError):
                prev_fp = fp
            state = {
                "fingerprint": prev_fp,
                "total_units": len(all_units),
                "sessions": [],
                "complete": False,
                "rebuilt_unix": time.time(),
            }
            console.print(
                f"[yellow][{cfg.run_id}] state.json unreadable; rebuilt from units[/yellow]"
            )
        if state["fingerprint"] != fp:
            raise ValueError(
                f"config fingerprint changed ({state['fingerprint']} → {fp}); "
                "a resumed run must measure exactly the same thing — use a new run_id"
            )
        if state.get("complete"):
            console.print(f"[{cfg.run_id}] already complete")
            return out
    else:
        units_dir.mkdir(parents=True)
        state = {
            "fingerprint": fp,
            "total_units": len(all_units),
            "sessions": [],
            "complete": False,
        }

    spec = load_workload(cfg.workload_path)
    if isinstance(spec, AgentSpec) and cfg.mode != "closed":
        raise ValueError("agent workload currently supports closed (concurrent sessions) only")
    tok = Tokenizer(cfg.tokenizer, cfg.tokenizer_revision, cfg.endpoint.disable_thinking)
    wl_salt = zlib.crc32(spec.name.encode()) * 1_000_003
    ep = cfg.endpoint
    bad = _quarantine_bad_units(units_dir)
    if bad:
        console.print(f"[yellow][{cfg.run_id}] re-measuring unreadable units: {bad}[/yellow]")
    for s_ in state["sessions"]:  # a session still "running" on disk ended by crash/power loss
        if s_.get("status") == "running":
            s_["status"] = "crashed"
    done = {p.stem for p in units_dir.glob("*.parquet")}
    session_no = len(state["sessions"])
    lag = LoopLag()
    t0_unix, t0 = time.time(), time.perf_counter_ns()
    container = container_info(cfg.container) if cfg.container else None

    if session_no > 0 and cfg.container:
        first_image = state["sessions"][0].get("image_id")
        if first_image and _image_id(container) != first_image:
            raise ValueError(
                f"server image changed ({first_image} → {_image_id(container)}); "
                "cannot mix images inside one run"
            )

    session = {
        "session": session_no,
        "started_unix": t0_unix,
        "image_id": _image_id(container),
        "gpu_placement": (container or {}).get("placement"),
        "quarantined_units": bad,
        "units_done": [],
        "status": "running",
    }
    state["sessions"].append(session)
    _atomic_write_json(state, out / "state.json")

    stopped = False
    tele = Telemetry(
        cfg.dcgm_metrics_url, ep.base_url.rstrip("/") + "/metrics" if cfg.engine_metrics else None
    )
    tele_dir = out / "telemetry"

    def flush_telemetry(name: str) -> None:
        tdf = tele.drain()
        if tdf is not None:
            tele_dir.mkdir(exist_ok=True)
            _atomic_write_parquet(tdf, tele_dir / f"{name}.parquet")

    try:
        async with make_session(max(cfg.concurrency or [1])) as http:
            models = await _wait_ready(http, ep.base_url)
            manifest = build_manifest(
                REPO,
                run_id=cfg.run_id,
                fingerprint=fp,
                config=json.loads(cfg.model_dump_json()),
                workload=spec.model_dump(),
                server_models=models,
                container=container,
                run_start_unix=t0_unix,
            )
            name = "manifest.json" if session_no == 0 else f"manifest_session{session_no}.json"
            _atomic_write_json(manifest, out / name)
            lag.start()
            tele.start()

            for pi, (conc, qps) in enumerate(points):
                todo = [r for r in range(cfg.rounds) if unit_key(pi, conc, qps, r) not in done]
                if not todo:
                    continue
                # warm-up once per point per session, unless explicitly disabled (warmup: 0)
                for rnd in [*todo] if cfg.warmup == 0 else [-1, *todo]:
                    if should_stop and should_stop():
                        stopped = True
                        break
                    if before_round and rnd >= 0:
                        await before_round()  # e.g. restart the server for a cold round
                        await _wait_ready(http, ep.base_url)
                    if guard:
                        await guard()  # e.g. wait until no foreign workload uses the GPUs
                        if should_stop and should_stop():
                            stopped = True
                            break
                    key = unit_key(pi, conc, qps, rnd)
                    phase = "warmup" if rnd < 0 else "measure"
                    # workload name is mixed in so different workloads on the same server never
                    # generate overlapping prompts (same seed → same leading words)
                    seed = wl_salt + cfg.seed * 7919 + pi * 104_729 + rnd + 1
                    if rnd < 0:  # fresh warm-up content per session
                        seed += 1_000_000 * session_no
                    base = {"run_id": cfg.run_id, "phase": phase, "round": rnd}
                    await _reset_cache(http, cfg.reset_cache_url)

                    if isinstance(spec, AgentSpec):
                        c = conc or 1
                        n = (
                            (cfg.warmup if cfg.warmup is not None else c)
                            if rnd < 0
                            else (cfg.sessions_per_round or 2 * c)
                        )
                        sess = await asyncio.to_thread(
                            make_sessions, spec, tok, n, cfg.seed, seed, f"p{pi}r{rnd + 1}s"
                        )
                        recs = await run_sessions(
                            http, ep, sess, c, t0_ns=t0, base=base, count_tokens=tok.count_text
                        )
                    else:
                        n = (
                            max(cfg.min_requests, cfg.waves * conc)
                            if conc
                            else max(cfg.min_requests, int(60 * (qps or 1)))
                        )
                        n = cfg.requests_per_round or n
                        if rnd < 0:
                            n = (
                                cfg.warmup
                                if cfg.warmup is not None
                                else (conc or max(4, int(qps or 1)))
                            )
                        reqs = await asyncio.to_thread(
                            make_requests, spec, tok, n, seed, f"p{pi}r{rnd + 1}-"
                        )
                        if conc:
                            recs = await run_closed(
                                http,
                                ep,
                                reqs,
                                conc,
                                t0_ns=t0,
                                base=base,
                                count_tokens=tok.count_text,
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

                    df = pl.DataFrame([r.model_dump(mode="json") for r in recs]).with_columns(
                        pl.lit(session_no).alias("session"), pl.lit(t0_unix).alias("t0_unix")
                    )
                    fname = f"{key}_s{session_no}" if rnd < 0 else key
                    _atomic_write_parquet(df, units_dir / f"{fname}.parquet")
                    flush_telemetry(f"{fname}_s{session_no}" if rnd >= 0 else fname)
                    if rnd >= 0:
                        session["units_done"].append(key)
                        _atomic_write_json(state, out / "state.json")
                    n_ok = sum(r.status == "ok" for r in recs)
                    console.print(f"[{cfg.run_id}] {key}: {n_ok}/{len(recs)} ok")
                if stopped:
                    break
            session["event_loop_lag"] = await lag.stop()
            await tele.stop()
            session["telemetry_scrape_errors"] = tele.errors
    except (asyncio.CancelledError, KeyboardInterrupt):
        session["status"] = "interrupted"
        raise
    finally:
        session["ended_unix"] = time.time()
        if session["status"] == "running":
            session["status"] = "stopped" if stopped else "ok"
        _atomic_write_json(state, out / "state.json")

    finished = {p.stem for p in units_dir.glob("*.parquet")}
    if not set(all_units) <= finished:
        raise RunInterrupted(
            f"{cfg.run_id}: {len(set(all_units) & finished)}/{len(all_units)} units"
        )

    _finalize(out, cfg.slo)
    state["complete"] = True
    _atomic_write_json(state, out / "state.json")
    return out


def _finalize(out: Path, slo: SLO) -> None:
    df = pl.concat(
        [pl.read_parquet(p) for p in sorted((out / "units").glob("*.parquet"))],
        how="diagonal_relaxed",
    )
    _atomic_write_parquet(df, out / "requests.parquet")
    summarize(df, slo).write_csv(out / "summary.csv")
    tparts = sorted((out / "telemetry").glob("*.parquet"))
    if tparts:
        _atomic_write_parquet(
            pl.concat([pl.read_parquet(p) for p in tparts]), out / "telemetry.parquet"
        )
    state = json.loads((out / "state.json").read_text())
    lags = {s["session"]: s.get("event_loop_lag") for s in state["sessions"]}
    (out / "client_health.json").write_text(json.dumps({"event_loop_lag": lags}, indent=2))
    worst = max((v["p99_ms"] for v in lags.values() if v), default=0)
    if worst > 10:
        console.print(
            f"[yellow]WARNING: client event-loop lag p99={worst:.1f} ms; "
            "client may be a bottleneck[/yellow]"
        )
