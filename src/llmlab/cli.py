"""`llmlab` command line."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import polars as pl
import typer
import uvloop
from rich.console import Console
from rich.table import Table

from llmlab.campaign import Campaign, parse_deadline, run_campaign, status_table
from llmlab.client import EndpointConfig
from llmlab.metrics import SLO
from llmlab.runner import RunConfig, RunInterrupted, run, run_status

app = typer.Typer(no_args_is_help=True, add_completion=False)
campaign_app = typer.Typer(no_args_is_help=True, help="Resumable experiment matrices.")
app.add_typer(campaign_app, name="campaign")
console = Console()


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


@app.command("run")
def run_cmd(
    workload: Annotated[Path, typer.Option(help="workloads/*.yaml")],
    model: Annotated[str, typer.Option(help="served model name")],
    base_url: Annotated[str, typer.Option()] = "http://localhost:8000",
    tokenizer: Annotated[str | None, typer.Option(help="HF id/path; default = --model")] = None,
    tokenizer_revision: Annotated[str | None, typer.Option()] = None,
    mode: Annotated[str, typer.Option(help="closed | open")] = "closed",
    concurrency: Annotated[str, typer.Option(help="comma list, closed mode")] = "1",
    qps: Annotated[str, typer.Option(help="comma list, open mode")] = "",
    rounds: Annotated[int, typer.Option()] = 3,
    requests: Annotated[int | None, typer.Option(help="requests per round")] = None,
    sessions: Annotated[int | None, typer.Option(help="agent sessions per round")] = None,
    warmup: Annotated[int | None, typer.Option()] = None,
    seed: Annotated[int, typer.Option()] = 0,
    run_id: Annotated[str | None, typer.Option()] = None,
    resume: Annotated[bool, typer.Option(help="continue an existing run_id")] = False,
    deadline: Annotated[str | None, typer.Option(help="'18:30', '+90m' or ISO")] = None,
    tag: Annotated[str, typer.Option(help="short config name used in the run id")] = "adhoc",
    out_dir: Annotated[Path, typer.Option()] = Path("results"),
    container: Annotated[str | None, typer.Option(help="server container name")] = None,
    reset_cache_url: Annotated[str | None, typer.Option()] = None,
    ignore_eos: Annotated[bool, typer.Option()] = True,
    disable_thinking: Annotated[bool, typer.Option()] = True,
    extra_body: Annotated[str | None, typer.Option(help="JSON merged into the request")] = None,
    timeout_s: Annotated[float, typer.Option()] = 600.0,
    slo_ttft_ms: Annotated[float, typer.Option()] = 2000.0,
    slo_tpot_ms: Annotated[float, typer.Option()] = 50.0,
) -> None:
    """Run a benchmark against an OpenAI-compatible endpoint and write results/<run_id>/."""
    wl = workload.stem
    rid = run_id or f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{tag}_{wl}_{mode}"
    cfg = RunConfig(
        run_id=rid,
        out_dir=out_dir,
        endpoint=EndpointConfig(
            base_url=base_url,
            model=model,
            timeout_s=timeout_s,
            ignore_eos=ignore_eos,
            disable_thinking=disable_thinking,
            seed=seed,
            extra_body=json.loads(extra_body) if extra_body else None,
        ),
        tokenizer=tokenizer or model,
        tokenizer_revision=tokenizer_revision,
        workload_path=workload,
        mode=mode,
        concurrency=[int(c) for c in _floats(concurrency)],
        qps=_floats(qps),
        rounds=rounds,
        requests_per_round=requests,
        sessions_per_round=sessions,
        warmup=warmup,
        seed=seed,
        reset_cache_url=reset_cache_url,
        container=container,
        slo=SLO(ttft_ms=slo_ttft_ms, tpot_ms=slo_tpot_ms),
    )
    dl = parse_deadline(deadline)
    try:
        out = uvloop.run(
            run(cfg, resume=resume, should_stop=lambda: bool(dl and time.time() >= dl))
        )
    except RunInterrupted as e:
        console.print(
            f"[yellow]stopped early ({e}); continue with --run-id {rid} --resume[/yellow]"
        )
        raise typer.Exit(3) from None
    console.print(f"results → {out}")
    show(out)


@app.command()
def show(run_dir: Path) -> None:
    """Print the summary table of a result directory."""
    df = pl.read_csv(run_dir / "summary.csv")
    cols = [
        c
        for c in [
            "concurrency",
            "target_qps",
            "rounds",
            "n_ok",
            "fail_rate",
            "req_per_s",
            "out_tok_per_s",
            "goodput_req_per_s",
            "ttft_ms_p50",
            "ttft_ms_p95",
            "tpot_ms_p50",
            "tpot_ms_p95",
            "e2e_ms_p95",
            "prefix_hit_rate",
        ]
        if c in df.columns and df[c].null_count() < len(df)
    ]
    t = Table(title=str(run_dir.name))
    for c in cols:
        t.add_column(c, justify="right")
    for row in df.select(cols).iter_rows():
        t.add_row(
            *["-" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v) for v in row]
        )
    console.print(t)
    health = run_dir / "client_health.json"
    if health.exists():
        console.print(f"client: {json.loads(health.read_text())}")


@app.command()
def resummarize(run_dir: Path, slo_ttft_ms: float = 2000.0, slo_tpot_ms: float = 50.0) -> None:
    """Recompute summary.csv from raw requests.parquet with a different SLO."""
    from llmlab.metrics import summarize

    df = pl.read_parquet(run_dir / "requests.parquet")
    out = run_dir / f"summary_ttft{int(slo_ttft_ms)}_tpot{int(slo_tpot_ms)}.csv"
    summarize(df, SLO(slo_ttft_ms, slo_tpot_ms)).write_csv(out)
    console.print(f"→ {out}")


@app.command()
def status(run_dir: Path) -> None:
    """Completed / total units of a (possibly interrupted) run."""
    console.print(run_status(run_dir))


@campaign_app.command("run")
def campaign_run(
    file: Path,
    deadline: Annotated[
        str | None, typer.Option(help="no new work after: '18:30', '+90m', ISO")
    ] = None,
    jobs: Annotated[str | None, typer.Option(help="comma-separated job ids (default: all)")] = None,
) -> None:
    """Run or resume a campaign. Ctrl-C once = stop after the current unit; twice = abort."""
    c = Campaign.load(file)
    only = {j.strip() for j in jobs.split(",")} if jobs else None
    console.print(status_table(c))
    complete = uvloop.run(run_campaign(c, parse_deadline(deadline), only))
    console.print(status_table(c))
    if not complete:
        console.print(
            f"[yellow]not finished; re-run `llmlab campaign run {file}` to resume[/yellow]"
        )
        raise typer.Exit(3)


@campaign_app.command("progress")
def campaign_progress(file: Path) -> None:
    """Machine-readable progress: `<done_units> <total_units> <complete:0|1>`."""
    from llmlab.campaign import bench_state

    c = Campaign.load(file)
    done = total = 0
    complete = True
    for job in c.jobs:
        for b in job.benchmarks:
            st = bench_state(c, job, b)
            cfg = c.run_config(job, b)
            done += st["done_units"]
            total += len(cfg.points()) * cfg.rounds
            complete &= bool(st["complete"])
    print(done, total, int(complete))


@campaign_app.command("status")
def campaign_status(file: Path) -> None:
    """Progress of every benchmark in a campaign (reads results/, no server needed)."""
    console.print(status_table(Campaign.load(file)))


if __name__ == "__main__":
    app()
