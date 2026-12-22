"""Campaigns: a resumable experiment matrix (server configs × benchmarks).

    name: m2-engines
    defaults: {rounds: 3, tokenizer_revision: <sha>}        # any RunConfig field
    jobs:
      - id: vllm-fa
        server:
          launch: [serve/vllm.sh, llmlab-vllm, "0", "8000", Qwen/Qwen3-32B-FP8]
          container: llmlab-vllm
          model: Qwen/Qwen3-32B-FP8
          base_url: http://localhost:8000
          env: {DOCKER_ENV: "-e VLLM_SERVER_DEV_MODE=1"}
        benchmarks:
          - {workload: workloads/chat-short.yaml, mode: closed, concurrency: [1, 4, 16]}
          - {id: agent-cold, workload: workloads/agent-multiturn.yaml, restart_server: per_round,
             warmup: 0}

Run ids are deterministic (`<campaign>__<job>__<benchmark>`), so re-running the same file
resumes: complete runs are skipped, partial runs continue at unit granularity, and a job's
server is only started if it still has work. Stopping:
  * deadline (`--deadline 18:30` / `+90m`): no new unit/job starts after it;
  * first SIGINT/SIGTERM: finish the unit in flight, then stop;
  * second signal: abort now (the unit in flight is discarded).
The server container started by the campaign is always removed on exit (by name only).
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import re
import signal
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table

from llmlab.client import EndpointConfig
from llmlab.metrics import SLO
from llmlab.runner import REPO, RunConfig, RunInterrupted, run, run_status

console = Console()

ENDPOINT_FIELDS = {"timeout_s", "ignore_eos", "disable_thinking", "extra_body"}


class ServerSpec(BaseModel):
    launch: list[str]  # command; must block until ready (serve/*.sh do)
    container: str
    model: str
    base_url: str = "http://localhost:8000"
    env: dict[str, str] = Field(default_factory=dict)
    tokenizer: str | None = None


class BenchSpec(BaseModel):
    model_config = {"extra": "allow"}  # any RunConfig / endpoint field
    workload: Path
    id: str | None = None
    # true: fresh server before this benchmark; per_round: fresh server before EVERY measured
    # round (true cold-cache rounds; combine with warmup: 0)
    restart_server: bool | Literal["per_round"] = False

    @property
    def name(self) -> str:
        if self.id:
            return self.id
        mode = (self.model_extra or {}).get("mode", "closed")
        return f"{self.workload.stem}_{mode}"


class Job(BaseModel):
    id: str
    server: ServerSpec
    benchmarks: list[BenchSpec]


class Campaign(BaseModel):
    name: str
    out_dir: Path = Path("results")
    defaults: dict[str, Any] = Field(default_factory=dict)
    jobs: list[Job]

    @classmethod
    def load(cls, path: Path) -> Campaign:
        return cls.model_validate(yaml.safe_load(path.read_text()))

    def run_id(self, job: Job, b: BenchSpec) -> str:
        return f"{self.name}__{job.id}__{b.name}"

    def run_config(self, job: Job, b: BenchSpec) -> RunConfig:
        opts = {**self.defaults, **(b.model_extra or {})}
        ep_opts = {k: opts.pop(k) for k in list(opts) if k in ENDPOINT_FIELDS}
        if "seed" in opts:
            ep_opts["seed"] = opts["seed"]
        slo = opts.pop("slo", None)
        return RunConfig(
            run_id=self.run_id(job, b),
            out_dir=self.out_dir,
            endpoint=EndpointConfig(
                base_url=job.server.base_url, model=job.server.model, **ep_opts
            ),
            tokenizer=job.server.tokenizer or job.server.model,
            # pin the tokenizer to the locked model revision unless set explicitly
            tokenizer_revision=opts.pop("tokenizer_revision", None)
            or _locked_revision(job.server.tokenizer or job.server.model),
            workload_path=b.workload,
            container=job.server.container,
            slo=SLO(**slo) if slo else SLO(),
            **opts,
        )


def _locked_revision(model: str) -> str | None:
    lock = REPO / "env" / "models.lock.tsv"
    for line in lock.read_text().splitlines() if lock.exists() else []:
        parts = line.split("\t")
        if parts[0] == model:
            return parts[1]
    return None


def parse_deadline(s: str | None) -> float | None:
    """'18:30' (next occurrence, local time), '+90m' / '+2h', or ISO datetime → unix time."""
    if not s:
        return None
    if m := re.fullmatch(r"\+(\d+(?:\.\d+)?)([mh])", s):
        return time.time() + float(m[1]) * (60 if m[2] == "m" else 3600)
    if re.fullmatch(r"\d{1,2}:\d{2}", s):
        now = datetime.now()
        h, mi = map(int, s.split(":"))
        t = now.replace(hour=h, minute=mi, second=0, microsecond=0)
        if t <= now:
            t += timedelta(days=1)
        return t.timestamp()
    return datetime.fromisoformat(s).timestamp()


def is_quality(b: BenchSpec) -> bool:
    from llmlab.workloads import QualitySpec, load_workload

    return isinstance(load_workload(b.workload), QualitySpec)


def bench_units(c: Campaign, job: Job, b: BenchSpec) -> int:
    if is_quality(b):
        return 1
    cfg = c.run_config(job, b)
    return len(cfg.points()) * cfg.rounds


def bench_state(c: Campaign, job: Job, b: BenchSpec) -> dict:
    out = c.out_dir / c.run_id(job, b)
    if is_quality(b):
        done = (out / "quality.json").exists()
        return {"run_id": out.name, "complete": done, "done_units": int(done), "total_units": 1}
    if not (out / "state.json").exists():
        return {"run_id": out.name, "complete": False, "done_units": 0, "total_units": None}
    return run_status(out)


def status_table(c: Campaign) -> Table:
    t = Table(title=f"campaign {c.name}")
    for col in ("job", "benchmark", "units", "sessions", "status"):
        t.add_column(col)
    for job in c.jobs:
        for b in job.benchmarks:
            s = bench_state(c, job, b)
            total = s["total_units"] if s["total_units"] is not None else bench_units(c, job, b)
            st = "done" if s["complete"] else ("partial" if s["done_units"] else "pending")
            t.add_row(job.id, b.name, f"{s['done_units']}/{total}", str(s.get("sessions", 0)), st)
    return t


class _Stop:
    def __init__(self, deadline: float | None):
        self.deadline = deadline
        self.requested = False
        self.task: asyncio.Task | None = None

    def __call__(self) -> bool:
        return self.requested or (self.deadline is not None and time.time() >= self.deadline)

    def on_signal(self) -> None:
        if not self.requested:
            self.requested = True
            console.print(
                "[yellow]stop requested: finishing the unit in flight "
                "(signal again to abort now)[/yellow]"
            )
        elif self.task:
            console.print("[red]aborting now[/red]")
            self.task.cancel()


async def _sh(cmd: list[str], env: dict[str, str]) -> None:
    proc = await asyncio.create_subprocess_exec(*cmd, cwd=REPO, env={**os.environ, **env})
    try:
        rc = await proc.wait()
    except asyncio.CancelledError:
        proc.terminate()
        raise
    if rc != 0:
        raise RuntimeError(f"command failed ({rc}): {' '.join(cmd)}")


async def _stop_container(name: str) -> None:
    if name.startswith("pod/"):
        from llmlab import k8s

        await asyncio.to_thread(k8s.down, name.removeprefix("pod/"))
        return
    p = await asyncio.create_subprocess_exec(
        "docker",
        "rm",
        "-f",
        name,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    await p.wait()


async def _run_quality(c: Campaign, job: Job, b: BenchSpec, cfg: RunConfig) -> None:
    import os

    from llmlab.quality import run_quality
    from llmlab.workloads import load_workload

    spec = load_workload(b.workload)
    ds = Path(os.path.expandvars(spec.dataset))
    res = await run_quality(
        c.out_dir / cfg.run_id, cfg.endpoint, ds, spec.n, spec.concurrency, spec.max_tokens
    )
    console.print(
        f"[{cfg.run_id}] accuracy {res['accuracy']:.3f} "
        f"(95% CI {res['ci95'][0]:.3f}-{res['ci95'][1]:.3f}, n={res['n']})"
    )


async def _gpu_exclusive(stop: _Stop, event: Callable[..., None], poll_s: float = 30) -> None:
    """Block while other workloads hold GPUs on the benchmark node (k8s jobs only)."""
    from llmlab import k8s

    if not await asyncio.to_thread(k8s.node_tainted):
        console.print(
            f"[yellow]node is not tainted with {k8s.TAINT_KEY}; other jobs may land "
            "on it (run scripts/k8s-window.sh start)[/yellow]"
        )
    waited = False
    while busy := await asyncio.to_thread(k8s.foreign_gpu_pods):
        if not waited:
            console.print(f"[yellow]GPU busy with foreign pods {busy}; waiting[/yellow]")
            event(kind="gpu_busy_wait", pods=busy)
            waited = True
        if stop():
            return
        await asyncio.sleep(poll_s)
    if waited:
        event(kind="gpu_free")


async def run_campaign(
    c: Campaign, deadline: float | None = None, only: set[str] | None = None
) -> bool:
    """Returns True if every selected benchmark is complete (`only`: subset of job ids)."""
    if only and (unknown := only - {j.id for j in c.jobs}):
        raise ValueError(f"unknown job ids: {sorted(unknown)}")
    stop = _Stop(deadline)
    stop.task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.on_signal)
    log = c.out_dir / "campaigns" / f"{c.name}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)

    def event(**kw: Any) -> None:
        with log.open("a") as f:
            f.write(json.dumps({"t": time.time(), **kw}) + "\n")

    event(kind="start", deadline=deadline)
    try:
        for job in c.jobs:
            if only and job.id not in only:
                continue
            pending = [b for b in job.benchmarks if not bench_state(c, job, b)["complete"]]
            if not pending:
                continue
            started = False
            try:
                for b in pending:
                    if stop():
                        return False
                    if not started or b.restart_server:
                        console.print(f"[bold]{job.id}[/bold]: starting server")
                        started = True  # set first: a failed launch must still be cleaned up
                        await _sh(job.server.launch, job.server.env)
                        event(kind="server_up", job=job.id)
                    cfg = c.run_config(job, b)
                    if job.server.container.startswith("pod/"):  # 1 Hz GPU + engine telemetry
                        from llmlab import k8s

                        cfg = cfg.model_copy(
                            update={
                                "dcgm_metrics_url": await asyncio.to_thread(k8s.dcgm_url),
                                "engine_metrics": True,
                            }
                        )
                    resume = (c.out_dir / cfg.run_id).exists()
                    event(kind="bench_start", run_id=cfg.run_id, resume=resume)
                    try:
                        restart = None
                        if b.restart_server == "per_round":
                            fresh = {"v": True}  # server was just (re)started above

                            async def restart(job=job, fresh=fresh) -> None:
                                if fresh["v"]:
                                    fresh["v"] = False  # first round reuses the fresh server
                                    return
                                event(kind="server_restart", job=job.id)
                                await _sh(job.server.launch, job.server.env)

                        guard = None
                        if job.server.container.startswith("pod/"):
                            guard = functools.partial(_gpu_exclusive, stop, event)
                        if is_quality(b):
                            await _run_quality(c, job, b, cfg)
                        else:
                            await run(
                                cfg,
                                resume=resume,
                                should_stop=stop,
                                before_round=restart,
                                guard=guard,
                            )
                        event(kind="bench_done", run_id=cfg.run_id)
                    except RunInterrupted as e:
                        event(kind="bench_stopped", run_id=cfg.run_id, detail=str(e))
                        return False
            finally:
                if started:
                    await asyncio.shield(_stop_container(job.server.container))
                    event(kind="server_down", job=job.id)
        return True
    except asyncio.CancelledError:
        event(kind="aborted")
        return False
    finally:
        event(kind="end")
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)
