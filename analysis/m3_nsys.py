"""1D: summarise Nsight Systems captures (kernel categories, GPU busy share, bandwidth of GEMMs).

Reads /data/llmlab-profiles/<scenario>.<n>.sqlite (exported by `nsys stats`) and writes
analysis/m3/nsys_summary.csv + analysis/m3/nsys_tables.md.

    uv run --group analysis python analysis/m3_nsys.py
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
PROFILES = Path("/data/llmlab-profiles")
LAYERS = 64

CATEGORIES = [  # first match wins; specific patterns before generic "gemm"
    (
        "FP8 activation quantisation",
        r"scale_1x128|per_token_group_quant|quant_fp8|scaled_fp8_quant",
    ),
    ("norm / RoPE / activation (fused Triton)", r"^triton_|rms_norm|rotary|silu|act_and_mul"),
    ("KV cache write", r"reshape_and_cache"),
    ("attention", r"flash|FlashAttn|attention|paged"),
    ("GEMM (FP8 DeepGEMM)", r"deep_gemm|sm90_fp8_gemm"),
    ("GEMM (lm_head BF16 / cuBLAS)", r"nvjet|cublas|gemm|Gemm"),
    ("sampling / logits", r"sampl|topk|top_k|argmax|softmax|logit"),
    ("other", r".*"),
]
# per-layer GEMM shapes (N, K) → weight bytes read per call (FP8: 1 B/param)
GEMM_SHAPES = {
    (51200, 5120): "MLP gate+up",
    (5120, 25600): "MLP down",
    (10240, 5120): "QKV proj",
    (5120, 8192): "O proj",
}
HBM_BW = 3.9e12


def category(name: str) -> str:
    for cat, pat in CATEGORIES:
        if re.search(pat, name):
            return cat
    return "other"


def busy_union(intervals: list[tuple[int, int]]) -> int:
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + ((cur_e - cur_s) if cur_e is not None else 0)


def analyse(db: Path) -> tuple[dict, pl.DataFrame]:
    con = sqlite3.connect(db)
    rows = con.execute(
        "SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN StringIds s ON k.demangledName = s.id"
    ).fetchall()
    con.close()
    df = pl.DataFrame(rows, schema=["start", "end", "name"], orient="row").with_columns(
        (pl.col("end") - pl.col("start")).alias("dur"),
        pl.col("name").map_elements(category, return_dtype=pl.Utf8).alias("category"),
    )
    span = df["end"].max() - df["start"].min()
    busy = busy_union(list(zip(df["start"].to_list(), df["end"].to_list(), strict=True)))
    # decode steps: one QKV GEMM per layer per forward pass
    qkv = df.filter(
        pl.col("name").str.contains(
            "10240, \\(unsigned int\\)5120|10240u, 5120u|<\\(unsigned int\\)10240"
        )
    )
    steps = qkv.height / LAYERS if qkv.height else None
    cats = (
        df.group_by("category")
        .agg(pl.col("dur").sum().alias("ns"), pl.len().alias("n"))
        .with_columns((pl.col("ns") / pl.col("ns").sum()).alias("share"))
        .sort("ns", descending=True)
    )
    # achieved bandwidth of the per-layer FP8 GEMMs (weights only; activations are tiny at decode)
    bw = {}
    for (n, k), label in GEMM_SHAPES.items():
        g = df.filter(pl.col("name").str.contains(f"\\(unsigned int\\){n}, \\(unsigned int\\){k},"))
        if g.height:
            avg = g["dur"].mean() / 1e9
            bw[label] = (n * k) / avg / HBM_BW
    summary = {
        "span_s": span / 1e9,
        "kernel_busy_share": busy / span,
        "steps": steps,
        "ms_per_step": (span / 1e6 / steps) if steps else None,
        "kernel_ms_per_step": (df["dur"].sum() / 1e6 / steps) if steps else None,
        **{f"bw_{k}": v for k, v in bw.items()},
    }
    return summary, cats


def main() -> None:
    out = REPO / "analysis" / "m3"
    out.mkdir(parents=True, exist_ok=True)
    md, rows = [], []
    for db in sorted(PROFILES.glob("*.sqlite")):
        scen = db.name.split(".")[0]
        s, cats = analyse(db)
        rows.append({"scenario": scen, **s})
        md.append(f"#### {scen}\n")
        md.append(
            f"capture {s['span_s']:.1f} s; GPU busy (union of kernels) "
            f"**{100 * s['kernel_busy_share']:.1f}%** of the capture; "
            + (
                f"{s['steps']:.0f} forward passes, {s['ms_per_step']:.2f} ms per pass "
                f"({s['kernel_ms_per_step']:.2f} ms of kernels)"
                if s["steps"]
                else ""
            )
            + "\n"
        )
        bws = {k[3:]: v for k, v in s.items() if k.startswith("bw_")}
        if bws:
            md.append(
                "FP8 GEMM achieved weight bandwidth (share of 3.9 TB/s): "
                + ", ".join(f"{k} {100 * v:.0f}%" for k, v in bws.items())
                + "\n"
            )
        md.append("| kernel category | share of kernel time | calls |\n|---|---:|---:|")
        for r in cats.iter_rows(named=True):
            md.append(f"| {r['category']} | {100 * r['share']:.1f}% | {r['n']:,} |")
        md.append("")
    pl.DataFrame(rows).write_csv(out / "nsys_summary.csv")
    (out / "nsys_tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
