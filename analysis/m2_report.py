"""M2 report: per-load-point statistics, goodput under workload SLOs, figures and tables.

Reads the raw per-request data of campaign `m2-engines-closed` (results/ or the archive on
/data/llmlab-results) and writes:
  analysis/m2/points.csv        one row per (engine config, workload, concurrency) — committed
  analysis/m2/tables.md         markdown tables used in docs/m2_findings_zh.md
  docs/figures/m2_*.png         figures

    uv run --group analysis python analysis/m2_report.py [--results DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

from llmlab.metrics import SLO, summarize

REPO = Path(__file__).resolve().parents[1]
CAMPAIGN = "m2-engines-closed"

# workload-specific SLOs (plan §3.4): RAG gets a relaxed TTFT target
SLOS = {"rag-long": SLO(ttft_ms=5000, tpot_ms=50)}
DEFAULT_SLO = SLO(ttft_ms=2000, tpot_ms=50)

# entity → (label, colour, marker); colours = reference categorical slots 1-4, fixed per entity
ENGINES = {
    "vllm-fa": ("vLLM · FlashAttention", "#257de0", "o"),
    "sglang": ("SGLang", "#f47230", "s"),
    "trtllm": ("TensorRT-LLM", "#00b894", "^"),
    "vllm-flashinfer": ("vLLM · FlashInfer", "#f2a600", "D"),
}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
WORKLOADS = ["chat-short", "rag-long", "gen-long", "agent-warm"]
WL_TITLE = {
    "chat-short": "chat-short (256 in / 256 out)",
    "rag-long": "rag-long (8k in / 256 out)",
    "gen-long": "gen-long (512 in / 2k out)",
    "agent-warm": "agent-multiturn, warm cache",
}


def _gpu_by_unit(run_dir: Path) -> dict[str, str]:
    st = json.loads((run_dir / "state.json").read_text())
    out = {}
    for s in st["sessions"]:
        gpu = next(
            (x.split(", ")[1] for x in (s.get("gpu_placement") or []) if "visible gpu: 0," in x),
            "?",
        )
        for u in s["units_done"]:
            out[u] = gpu
    return out


def load_points(results: Path) -> pl.DataFrame:
    rows = []
    for d in sorted(results.glob(f"{CAMPAIGN}__*")):
        job, bench = d.name.split("__")[1:]
        wl = bench.removesuffix("_closed")
        engine = job.removesuffix("-nocache")
        cache = (
            "nocache"
            if job.endswith("nocache")
            else "cold"
            if wl == "agent-cold"
            else "warm"
            if wl.startswith("agent")
            else "-"
        )
        workload = "agent" if wl.startswith("agent") else wl
        df = pl.read_parquet(d / "requests.parquet")
        slo = SLOS.get(workload, DEFAULT_SLO)
        s = summarize(df, slo)
        gpus = _gpu_by_unit(d)
        # every unit of a load point ran on one GPU (checked); take it from round 0
        s = s.with_columns(
            pl.col("concurrency")
            .map_elements(
                lambda c, g=gpus: next((v for k, v in g.items() if f"_c{c}_r0" in k), "?"),
                return_dtype=pl.Utf8,
            )
            .alias("gpu"),
            pl.lit(job).alias("job"),
            pl.lit(engine).alias("engine"),
            pl.lit(workload).alias("workload"),
            pl.lit(cache).alias("cache"),
            pl.lit(slo.ttft_ms).alias("slo_ttft_ms"),
            pl.lit(slo.tpot_ms).alias("slo_tpot_ms"),
        )
        rows.append(s)
    df = pl.concat(rows, how="diagonal_relaxed")
    first_gpu = df.sort("job").filter(pl.col("job") == "vllm-fa")["gpu"][0]
    return df.with_columns((pl.col("gpu") != first_gpu).alias("gpu_b"))


# ---------------------------------------------------------------- figures
def _ms_fmt(v, _pos=None) -> str:
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


def _style(ax, ylabel: str, logy: bool = False, xticks: list[int] | None = None) -> None:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

    ax.set_xscale("log", base=2)
    if xticks:
        ax.xaxis.set_major_locator(FixedLocator(xticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
    if logy:
        ax.set_yscale("log")
        from matplotlib.ticker import LogLocator

        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(_ms_fmt))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.set_xlabel("concurrency", color=INK2, fontsize=9)


def _series(df: pl.DataFrame, wl: str, engine: str) -> pl.DataFrame:
    key = "agent" if wl == "agent-warm" else wl
    q = df.filter((pl.col("workload") == key) & (pl.col("engine") == engine))
    if wl == "agent-warm":
        q = q.filter(pl.col("cache") == "warm")
    return q.sort("concurrency")


def _plot_lines(ax, df, wl, metric, engines):
    for e in engines:
        s = _series(df, wl, e)
        if s.is_empty():
            continue
        _, color, marker = ENGINES[e]
        x, y, b = s["concurrency"].to_list(), s[metric].to_list(), s["gpu_b"].to_list()
        ax.plot(x, y, color=color, linewidth=2, solid_capstyle="round", zorder=2)
        for xi, yi, bi in zip(x, y, b, strict=True):  # hollow marker = measured on GPU B
            ax.plot(
                xi,
                yi,
                marker=marker,
                markersize=6.5,
                color=color,
                markerfacecolor="white" if bi else color,
                markeredgecolor=color if bi else "white",
                markeredgewidth=1.6 if bi else 1.2,
                zorder=3,
            )


def _end_labels(ax, df, wl, metric, engines) -> None:
    ends = []
    for e in engines:
        q = _series(df, wl, e)
        if not q.is_empty():
            ends.append((q[metric][-1], q["concurrency"][-1], ENGINES[e][0]))
    to_frac = ax.transAxes.inverted().transform
    pts = sorted((to_frac(ax.transData.transform((x, y)))[1], lab) for y, x, lab in ends)
    placed: list[float] = []
    for yf, _ in pts:
        placed.append(max(yf, placed[-1] + 0.085) if placed else yf)
    shift = max(0.0, placed[-1] - 1.0) if placed else 0.0
    for (_, lab), yf in zip(pts, placed, strict=True):
        ax.text(
            1.02,
            yf - shift,
            lab.split(" ·")[0],
            transform=ax.transAxes,
            va="center",
            ha="left",
            fontsize=7.5,
            color=INK,
            clip_on=False,
        )


def fig_throughput(df: pl.DataFrame, out: Path) -> None:
    engines = ["vllm-fa", "sglang", "trtllm"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.9))
    for ax, wl in zip(axes, WORKLOADS, strict=True):
        _style(ax, "output tokens / s", xticks=_series(df, wl, "vllm-fa")["concurrency"].to_list())
        _plot_lines(ax, df, wl, "out_tok_per_s", engines)
        ax.figure.canvas.draw()  # finalize limits before placing labels
        _end_labels(ax, df, wl, "out_tok_per_s", engines)
        ax.set_title(WL_TITLE[wl], fontsize=10, color=INK, loc="left")
    _legend(fig, engines)
    fig.suptitle(
        "Output throughput vs. concurrency — Qwen3-32B-FP8, 1 × H100 NVL, default configs",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_latency(df: pl.DataFrame, out: Path) -> None:
    engines = ["vllm-fa", "sglang", "trtllm"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for j, wl in enumerate(WORKLOADS):
        key = "agent" if wl == "agent-warm" else wl
        slo = SLOS.get(key, DEFAULT_SLO)
        for i, (metric, ylabel, logy, ref) in enumerate(
            [
                ("ttft_ms_p95", "TTFT P95 (ms, log)", True, slo.ttft_ms),
                ("tpot_ms_p50", "TPOT P50 (ms)", False, slo.tpot_ms),
            ]
        ):
            ax = axes[i, j]
            _style(ax, ylabel, logy, xticks=_series(df, wl, "vllm-fa")["concurrency"].to_list())
            _plot_lines(ax, df, wl, metric, engines)
            ax.axhline(ref, color=INK2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
            ax.annotate(
                f"SLO {ref / 1000:g} s" if ref >= 1000 else f"SLO {ref:g} ms",
                (ax.get_xlim()[0], ref),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=7.5,
                color=INK2,
            )
            if i == 0:
                ax.set_title(WL_TITLE[wl], fontsize=10, color=INK, loc="left")
    _legend(fig, engines)
    fig.suptitle(
        "Latency vs. concurrency (dashed: SLO used for goodput)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_cache(df: pl.DataFrame, out: Path, conc: int = 8) -> None:
    engines = ["vllm-fa", "sglang", "trtllm"]
    states = [("warm", "warm"), ("cold", "cold (fresh server)"), ("nocache", "prefix cache off")]
    a = df.filter((pl.col("workload") == "agent") & (pl.col("concurrency") == conc))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    width = 0.26
    for ax, (metric, ylabel) in zip(
        axes,
        [("ttft_ms_p95", "TTFT P95 (ms)"), ("out_tok_per_s", "output tokens / s")],
        strict=True,
    ):
        for k, e in enumerate(engines):
            label, color, _ = ENGINES[e]
            xs, ys, hollow = [], [], []
            for si, (st, _) in enumerate(states):
                r = a.filter((pl.col("engine") == e) & (pl.col("cache") == st))
                if r.height:
                    xs.append(si + (k - 1) * (width + 0.02))
                    ys.append(r[metric][0])
                    hollow.append(r["gpu_b"][0])
            ax.bar(
                xs,
                ys,
                width=width,
                color=color,
                edgecolor="white",
                linewidth=2,
                label=label.split(" ·")[0],
                zorder=2,
            )
            for x, y, h in zip(xs, ys, hollow, strict=True):
                if h:  # GPU B: hatched overlay as secondary encoding
                    ax.bar(
                        x,
                        y,
                        width=width,
                        color="none",
                        edgecolor="white",
                        hatch="////",
                        linewidth=0,
                        zorder=3,
                    )
        ax.set_xticks(range(len(states)), [s[1] for s in states], fontsize=9, color=INK2)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(
        f"Prefix cache effect — agent-multiturn, {conc} concurrent sessions "
        "(≈6k-token shared system prompt; hatched = measured on GPU B)",
        x=0.01,
        ha="left",
        fontsize=10.5,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _legend(fig, engines) -> None:
    from matplotlib.lines import Line2D

    h = [
        Line2D(
            [],
            [],
            color=ENGINES[e][1],
            marker=ENGINES[e][2],
            linewidth=2,
            markersize=6,
            markeredgecolor="white",
            label=ENGINES[e][0],
        )
        for e in engines
    ]
    h.append(
        Line2D(
            [],
            [],
            color=INK2,
            marker="o",
            linestyle="none",
            markerfacecolor="white",
            markersize=6,
            label="hollow marker = measured on GPU B (after VM move)",
        )
    )
    fig.legend(
        handles=h,
        loc="lower left",
        ncol=len(h),
        frameon=False,
        fontsize=8.5,
        labelcolor=INK,
        bbox_to_anchor=(0.01, 0.0),
    )


# ---------------------------------------------------------------- tables
def _fmt(v, nd=0):
    return "–" if v is None else f"{v:,.{nd}f}"


def tables(df: pl.DataFrame) -> str:
    md = []
    # 1A: FlashAttention vs FlashInfer
    md.append("### 1A vLLM attention backend: FlashInfer relative to FlashAttention\n")
    md.append(
        "| workload | conc | out tok/s FA | out tok/s FI | Δ | TTFT P95 Δ | TPOT P50 FA → FI (ms) |"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for wl in ["chat-short", "rag-long"]:
        fa = df.filter((pl.col("job") == "vllm-fa") & (pl.col("workload") == wl)).sort(
            "concurrency"
        )
        fi = df.filter((pl.col("job") == "vllm-flashinfer") & (pl.col("workload") == wl)).sort(
            "concurrency"
        )
        for a, b in zip(fa.iter_rows(named=True), fi.iter_rows(named=True), strict=True):
            md.append(
                f"| {wl} | {a['concurrency']} | {_fmt(a['out_tok_per_s'])} | {_fmt(b['out_tok_per_s'])} | "
                f"{100 * (b['out_tok_per_s'] / a['out_tok_per_s'] - 1):+.1f}% | "
                f"{100 * (b['ttft_ms_p95'] / a['ttft_ms_p95'] - 1):+.1f}% | "
                f"{a['tpot_ms_p50']:.1f} → {b['tpot_ms_p50']:.1f} |"
            )
    # 1B: best goodput per engine per workload
    md.append(
        "\n### 1B Peak goodput (requests/s meeting TTFT and TPOT SLO) and the concurrency where it occurs\n"
    )
    md.append("| workload (SLO) | vLLM | SGLang | TensorRT-LLM |")
    md.append("|---|---:|---:|---:|")
    for wl, key in [
        ("chat-short", "chat-short"),
        ("rag-long", "rag-long"),
        ("gen-long", "gen-long"),
        ("agent-warm", "agent"),
    ]:
        slo = SLOS.get(key, DEFAULT_SLO)
        cells = []
        for e in ["vllm-fa", "sglang", "trtllm"]:
            s = _series(df, wl, e)
            r = s.sort("goodput_req_per_s", descending=True).row(0, named=True)
            mark = " †" if r["gpu_b"] else ""
            cells.append(
                f"{r['goodput_req_per_s']:.2f} @ c={r['concurrency']} "
                f"({100 * r['slo_attain']:.0f}% in SLO){mark}"
            )
        md.append(
            f"| {wl} (TTFT ≤ {slo.ttft_ms / 1000:g} s, TPOT ≤ {slo.tpot_ms:g} ms) | "
            + " | ".join(cells)
            + " |"
        )
    md.append("\n† measured on GPU B (VM moved to other hardware mid-campaign).\n")
    # 1B: single-stream and saturation
    md.append("### 1B Single stream (c=1) and highest concurrency\n")
    md.append("| workload | metric | vLLM | SGLang | TensorRT-LLM |")
    md.append("|---|---|---:|---:|---:|")
    for wl in ["chat-short", "rag-long", "gen-long"]:
        for c, metric, lab, nd in [
            (1, "tpot_ms_p50", "TPOT P50 @ c=1 (ms)", 1),
            (1, "ttft_ms_p50", "TTFT P50 @ c=1 (ms)", 0),
            (None, "out_tok_per_s", "out tok/s @ max c", 0),
        ]:
            vals = []
            for e in ["vllm-fa", "sglang", "trtllm"]:
                s = _series(df, wl, e)
                r = s.row(0 if c == 1 else -1, named=True)
                vals.append(_fmt(r[metric], nd) + (" †" if r["gpu_b"] else ""))
            cmax = _series(df, wl, "vllm-fa")["concurrency"].max()
            md.append(f"| {wl} | {lab.replace('max c', f'c={cmax}')} | " + " | ".join(vals) + " |")
    # prefix cache
    md.append("\n### Prefix cache states, agent-multiturn\n")
    md.append(
        "| engine | conc | warm TTFT P95 | cold TTFT P95 | no-cache TTFT P95 | warm / no-cache out tok/s |"
    )
    md.append("|---|---:|---:|---:|---:|---:|")
    a = df.filter(pl.col("workload") == "agent")
    for e in ["vllm-fa", "sglang", "trtllm"]:
        for c in [4, 8, 16, 32]:
            g = {
                st: a.filter(
                    (pl.col("engine") == e) & (pl.col("cache") == st) & (pl.col("concurrency") == c)
                )
                for st in ["warm", "cold", "nocache"]
            }
            if g["warm"].is_empty():
                continue
            w, n = g["warm"].row(0, named=True), g["nocache"].row(0, named=True)
            cold = _fmt(g["cold"]["ttft_ms_p95"][0]) if g["cold"].height else "–"
            md.append(
                f"| {ENGINES[e][0].split(' ·')[0]} | {c} | {_fmt(w['ttft_ms_p95'])} | {cold} | "
                f"{_fmt(n['ttft_ms_p95'])} | {w['out_tok_per_s'] / n['out_tok_per_s']:.1f}× |"
            )
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=REPO / "results")
    args = ap.parse_args()
    df = load_points(args.results)
    outdir = REPO / "analysis" / "m2"
    outdir.mkdir(parents=True, exist_ok=True)
    keep = [c for c in df.columns if not c.endswith("_std")] + [
        c for c in df.columns if c.endswith("_std")
    ]
    df.select(keep).sort("workload", "cache", "engine", "concurrency").write_csv(
        outdir / "points.csv"
    )
    (outdir / "tables.md").write_text(tables(df))
    figs = REPO / "docs" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    fig_throughput(df, figs / "m2_throughput.png")
    fig_latency(df, figs / "m2_latency.png")
    fig_cache(df, figs / "m2_prefix_cache.png")
    print(f"{df.height} load points; GPU B points: {df.filter(pl.col('gpu_b')).height}")


if __name__ == "__main__":
    main()
