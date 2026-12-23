"""M3 report: precision (1C) and bottleneck analysis (1D) for vLLM on Qwen3-32B.

Reads results/m3-precision__* (requests.parquet, telemetry.parquet, quality.*) and writes
  analysis/m3/points.csv   per load point: latency/throughput + mean GPU & engine telemetry
  analysis/m3/tables.md    tables used in docs/m3_findings_zh.md
  docs/figures/m3_*.png

    uv run --group analysis python analysis/m3_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))
from m2_report import (  # noqa: E402
    AXIS,
    GRID,
    INK,
    INK2,
    _ms_fmt,  # noqa: F401
    _style,
)
from roofline import CONFIGS  # noqa: E402

from llmlab.metrics import SLO, round_stats  # noqa: E402
from llmlab.quality import compare  # noqa: E402

CAMPAIGN = "m3-precision"
RESULTS = REPO / "results"
# entities of this report, reference categorical slots 1-3 in order
CFG = {
    "vllm-fp8": ("FP8 weights · BF16 KV", "#257de0", "o"),
    "vllm-fp8-kv8": ("FP8 weights · FP8 KV", "#f47230", "s"),
    "vllm-bf16": ("BF16 weights · BF16 KV", "#00b894", "^"),
}
SLOS = {"rag-long": SLO(5000, 50)}
TELE = {
    "DCGM_FI_PROF_DRAM_ACTIVE": "dram_active",
    "DCGM_FI_PROF_SM_ACTIVE": "sm_active",
    "DCGM_FI_PROF_SM_OCCUPANCY": "sm_occupancy",
    "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE": "tensor_active",
    "DCGM_FI_DEV_POWER_USAGE": "power_w",
    "DCGM_FI_DEV_SM_CLOCK": "sm_clock_mhz",
    "vllm:kv_cache_usage_perc": "kv_usage",
    "vllm:num_requests_running": "running",
    "vllm:num_requests_waiting": "waiting",
}
WL = ["chat-short", "rag-long", "gen-long", "agent"]
WL_TITLE = {
    "chat-short": "chat-short (256 / 256)",
    "rag-long": "rag-long (8k / 256)",
    "gen-long": "gen-long (512 / 2k)",
    "agent": "agent-multiturn (warm)",
}


def _gpu_of_units(st: dict) -> dict[str, str]:
    out = {}
    for s in st["sessions"]:
        g = next(
            (x.split(", ")[1] for x in (s.get("gpu_placement") or []) if "visible gpu: 0," in x),
            "?",
        )
        for u in s["units_done"]:
            out[u] = g
    return out


def load_points() -> pl.DataFrame:
    rows = []
    for d in sorted(RESULTS.glob(f"{CAMPAIGN}__*")):
        job, bench = d.name.split("__")[1:]
        if not (d / "requests.parquet").exists():
            continue
        wl = "agent" if bench.startswith("agent") else bench.removesuffix("_closed")
        slo = SLOS.get(wl, SLO(2000, 50))
        req = pl.read_parquet(d / "requests.parquet").filter(pl.col("phase") == "measure")
        tel = (
            pl.read_parquet(d / "telemetry.parquet") if (d / "telemetry.parquet").exists() else None
        )
        gpus = _gpu_of_units(json.loads((d / "state.json").read_text()))
        for (conc,), g in req.group_by(["concurrency"], maintain_order=True):
            per_round = []
            for (rnd,), r in g.group_by(["round"], maintain_order=True):
                s = round_stats(r, slo)
                t0 = r["t0_unix"][0]
                a, b = t0 + r["t_send_ns"].min() / 1e9, t0 + r["t_end_ns"].max() / 1e9
                unit = next((k for k in gpus if k.endswith(f"_c{conc}_r{rnd}")), None)
                gpu = gpus.get(unit, "?")
                s["gpu"] = gpu
                if tel is not None:
                    w = tel.filter(
                        (pl.col("t_unix") >= a)
                        & (pl.col("t_unix") <= b)
                        & pl.col("metric").is_in(list(TELE))
                    )
                    w = w.filter((pl.col("source") == "engine") | (pl.col("gpu") == gpu))
                    for m, v in w.group_by("metric").agg(pl.col("value").mean()).iter_rows():
                        s[TELE[m]] = v
                per_round.append(s)
            row = {
                "job": job,
                "workload": wl,
                "concurrency": conc,
                "rounds": len(per_round),
                "gpus": ",".join(sorted({p["gpu"][:12] for p in per_round})),
            }
            for k in per_round[0]:
                if k == "gpu":
                    continue
                vals = [p[k] for p in per_round if p.get(k) is not None]
                row[k] = sum(vals) / len(vals) if vals else None
            rows.append(row)
    df = pl.DataFrame(rows)
    ref = df.filter(pl.col("job") == "vllm-fp8")["gpus"][0]
    return df.with_columns((pl.col("gpus") != ref).alias("gpu_b"))


def _series(df, job, wl):
    return df.filter((pl.col("job") == job) & (pl.col("workload") == wl)).sort("concurrency")


def _lines(ax, df, wl, metric, jobs=tuple(CFG)):
    for j in jobs:
        s = _series(df, j, wl)
        if s.is_empty():
            continue
        _, color, marker = CFG[j]
        x, y, b = s["concurrency"].to_list(), s[metric].to_list(), s["gpu_b"].to_list()
        ax.plot(x, y, color=color, linewidth=2, zorder=2)
        for xi, yi, bi in zip(x, y, b, strict=True):
            ax.plot(
                xi,
                yi,
                marker=marker,
                markersize=6.5,
                color=color,
                markerfacecolor="white" if bi else color,
                markeredgecolor=color if bi else "white",
                markeredgewidth=1.4,
                zorder=3,
            )


def _legend(fig, extra=None):
    from matplotlib.lines import Line2D

    h = [
        Line2D(
            [], [], color=c, marker=m, linewidth=2, markersize=6, markeredgecolor="white", label=lab
        )
        for lab, c, m in CFG.values()
    ]
    h += extra or []
    h.append(
        Line2D(
            [],
            [],
            color=INK2,
            marker="o",
            linestyle="none",
            markerfacecolor="white",
            markersize=6,
            label="hollow = point (partly) measured on another GPU",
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


def fig_precision(df, out):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for j, wl in enumerate(WL):
        xt = _series(df, "vllm-fp8", wl)["concurrency"].to_list()
        for i, (metric, ylab) in enumerate(
            [("out_tok_per_s", "output tokens / s"), ("tpot_ms_p50", "TPOT P50 (ms)")]
        ):
            ax = axes[i, j]
            _style(ax, ylab, xticks=xt)
            _lines(ax, df, wl, metric)
            if i == 0:
                ax.set_title(WL_TITLE[wl], fontsize=10, color=INK, loc="left")
    _legend(fig)
    fig.suptitle(
        "Precision on vLLM v0.34 — Qwen3-32B, 1 × H100 NVL",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_roofline(df, out):
    """Measured TPOT vs the memory-bandwidth floor, chat-short (context ≈ 256 + 128)."""
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    xt = _series(df, "vllm-fp8", "chat-short")["concurrency"].to_list()
    _style(ax, "TPOT P50 (ms)", xticks=xt)
    for j, (_, color, marker) in CFG.items():
        s = _series(df, j, "chat-short")
        x = s["concurrency"].to_list()
        floor = [CONFIGS[j].tpot_floor_ms(c, 384) for c in x]
        ax.plot(
            x,
            s["tpot_ms_p50"].to_list(),
            color=color,
            linewidth=2,
            marker=marker,
            markersize=6,
            markeredgecolor="white",
        )
        ax.plot(x, floor, color=color, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.set_title(
        "Measured (solid) vs HBM-bandwidth floor (dashed)", fontsize=10, color=INK, loc="left"
    )
    ax = axes[1]
    _style(ax, "floor / measured TPOT  (bandwidth efficiency)", xticks=xt)
    for j, (_, color, marker) in CFG.items():
        s = _series(df, j, "chat-short")
        x = s["concurrency"].to_list()
        eff = [
            CONFIGS[j].tpot_floor_ms(c, 384) / t for c, t in zip(x, s["tpot_ms_p50"], strict=True)
        ]
        ax.plot(
            x, eff, color=color, linewidth=2, marker=marker, markersize=6, markeredgecolor="white"
        )
        _ = marker
    ax.set_ylim(0, 1)
    ax.set_title(
        "Share of the bandwidth-bound minimum achieved", fontsize=10, color=INK, loc="left"
    )
    _legend(fig, [Line2D([], [], color=INK2, linestyle=(0, (4, 3)), label="roofline floor")])
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_gpu(df, out, job="vllm-fp8"):
    """DCGM activity vs concurrency for decode-heavy (chat-short) and prefill-heavy (rag-long)."""
    from matplotlib.lines import Line2D

    series = [
        ("dram_active", "DRAM active", "#257de0", "o"),
        ("sm_active", "SM active", "#f47230", "s"),
        ("tensor_active", "Tensor pipe active", "#00b894", "^"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for k, wl in enumerate(["chat-short", "rag-long"]):
        s = _series(df, job, wl)
        ax = axes[k]
        _style(ax, "ratio of cycles", xticks=s["concurrency"].to_list())
        for m, _lab, c, mk in series:
            ax.plot(
                s["concurrency"],
                s[m],
                color=c,
                linewidth=2,
                marker=mk,
                markersize=6,
                markeredgecolor="white",
            )
        ax.set_ylim(0, 1)
        ax.set_title(f"{WL_TITLE[wl]}: utilisation", fontsize=10, color=INK, loc="left")
    for k, (m, ylab, ttl) in enumerate(
        [
            ("power_w", "board power (W)", "power (limit 400 W)"),
            ("sm_clock_mhz", "SM clock (MHz)", "SM clock (max 1785)"),
        ]
    ):
        ax = axes[2 + k]
        for wl, c, mk in [("chat-short", INK, "o"), ("rag-long", INK2, "D")]:
            s = _series(df, job, wl)
            _style(ax, ylab, xticks=[1, 4, 16, 64])
            ax.plot(
                s["concurrency"],
                s[m],
                color=c,
                linewidth=2,
                marker=mk,
                markersize=6,
                markeredgecolor="white",
                label=wl,
            )
        ax.axhline(400 if m == "power_w" else 1785, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_ylim(*((300, 410) if m == "power_w" else (600, 1850)))
        ax.set_title(ttl, fontsize=10, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    h = [
        Line2D([], [], color=c, marker=mk, linewidth=2, markeredgecolor="white", label=lab)
        for _m, lab, c, mk in series
    ]
    fig.legend(
        handles=h,
        loc="lower left",
        ncol=3,
        frameon=False,
        fontsize=8.5,
        labelcolor=INK,
        bbox_to_anchor=(0.01, 0.0),
    )
    fig.suptitle(
        f"GPU activity (DCGM, 1 s, mean over the measurement window) — {CFG[job][0]}",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def tables(df) -> str:
    md = [
        "### Quality (GSM8K test, 1,319 questions, greedy)\n",
        "| config | accuracy | 95% CI | truncated | vs BF16: only-BF16-correct / only-this-correct | McNemar p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    qdir = {j: RESULTS / f"{CAMPAIGN}__{j}__gsm8k" for j in CFG}
    for j in CFG:
        q = json.loads((qdir[j] / "quality.json").read_text())
        if j == "vllm-bf16":
            cmp_ = "–"
            p = "–"
        else:
            c = compare(qdir["vllm-bf16"], qdir[j])
            cmp_, p = f"{c['only_a_correct']} / {c['only_b_correct']}", f"{c['p_value']:.2f}"
        md.append(
            f"| {CFG[j][0]} | {100 * q['accuracy']:.1f}% | {100 * q['ci95'][0]:.1f}–"
            f"{100 * q['ci95'][1]:.1f}% | {q['truncated']} | {cmp_} | {p} |"
        )
    md += [
        "\n### Throughput and latency by precision\n",
        "| workload | conc | out tok/s FP8 / FP8-KV / BF16 | TPOT P50 ms FP8 / FP8-KV / BF16 | TTFT P95 ms FP8 / FP8-KV / BF16 | KV usage FP8 / FP8-KV / BF16 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for wl in WL:
        for c in _series(df, "vllm-fp8", wl)["concurrency"].to_list():
            vals = {j: _series(df, j, wl).filter(pl.col("concurrency") == c) for j in CFG}

            def cell(metric, nd=0, pct=False, vals=vals):
                out = []
                for j in CFG:
                    v = vals[j]
                    if v.is_empty() or v[metric][0] is None:
                        out.append("–")
                        continue
                    x = v[metric][0] * (100 if pct else 1)
                    out.append(f"{x:,.{nd}f}{'%' if pct else ''}" + (" †" if v["gpu_b"][0] else ""))
                return " / ".join(out)

            md.append(
                f"| {wl} | {c} | {cell('out_tok_per_s')} | {cell('tpot_ms_p50', 1)} | "
                f"{cell('ttft_ms_p95')} | {cell('kv_usage', 0, True)} |"
            )
    md += [
        "\n† (partly) measured on another physical GPU (see env/hardware.md; ≈2–3 % GPU-to-GPU).\n",
        "### Decode vs the HBM-bandwidth floor (chat-short, context ≈ 384)\n",
        "| config | conc | TPOT P50 | floor | efficiency | DRAM active | SM active | Tensor active | power W | SM MHz |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for j in CFG:
        for r in _series(df, j, "chat-short").iter_rows(named=True):
            fl = CONFIGS[j].tpot_floor_ms(r["concurrency"], 384)

            def f(k, nd=2, r=r):
                return "–" if r.get(k) is None else f"{r[k]:.{nd}f}"

            md.append(
                f"| {CFG[j][0]} | {r['concurrency']} | {r['tpot_ms_p50']:.1f} | {fl:.1f} | "
                f"{100 * fl / r['tpot_ms_p50']:.0f}% | {f('dram_active')} | {f('sm_active')} | "
                f"{f('tensor_active')} | {f('power_w', 0)} | {f('sm_clock_mhz', 0)} |"
            )
    md += [
        "\n### Prefill vs the compute floor (rag-long, c=1, 8,192 prompt tokens)\n",
        "| config | TTFT P50 ms | floor ms (dense tensor peak) | efficiency | Tensor active |",
        "|---|---:|---:|---:|---:|",
    ]
    for j in CFG:
        r = _series(df, j, "rag-long").row(0, named=True)
        fl = CONFIGS[j].prefill_floor_ms(8192)
        ta = "–" if r.get("tensor_active") is None else f"{r['tensor_active']:.2f}"
        md.append(
            f"| {CFG[j][0]} | {r['ttft_ms_p50']:.0f} | {fl:.0f} | {100 * fl / r['ttft_ms_p50']:.0f}% | {ta} |"
        )
    return "\n".join(md) + "\n"


def main() -> None:
    df = load_points()
    out = REPO / "analysis" / "m3"
    out.mkdir(parents=True, exist_ok=True)
    df.sort("job", "workload", "concurrency").write_csv(out / "points.csv")
    (out / "tables.md").write_text(tables(df))
    figs = REPO / "docs" / "figures"
    fig_precision(df, figs / "m3_precision.png")
    fig_roofline(df, figs / "m3_roofline.png")
    fig_gpu(df, figs / "m3_gpu_activity.png")
    print(f"{df.height} load points; on another GPU: {df.filter(pl.col('gpu_b')).height}")
    _ = (AXIS, GRID)


if __name__ == "__main__":
    main()
