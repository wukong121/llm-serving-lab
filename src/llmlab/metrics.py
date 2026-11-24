"""Aggregate per-request records into per-load-point statistics.

Definitions (also documented in docs/methodology):
* TTFT = first output token time − send time.
* TPOT = (E2E − TTFT) / (output_tokens − 1); a per-request average, not per-chunk.
* Goodput = rate of requests that individually meet BOTH the TTFT and TPOT SLO,
  divided by the measurement window of that round.
* Percentiles are computed per round; the summary reports the mean and std across rounds.
  P99 is reported only when a round has >= `MIN_N_P99` successful requests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

MIN_N_P99 = 100
LOAD_KEYS = ["mode", "concurrency", "target_qps"]


@dataclass
class SLO:
    ttft_ms: float = 2000.0
    tpot_ms: float = 50.0


def _pct(s: pl.Series, q: float) -> float | None:
    s = s.drop_nulls()
    return float(np.percentile(s.to_numpy(), q)) if len(s) else None


def round_stats(df: pl.DataFrame, slo: SLO) -> dict:
    ok = df.filter(pl.col("status") == "ok")
    t_start = df["t_send_ns"].min()
    t_end = df["t_end_ns"].max()
    window_s = (t_end - t_start) / 1e9 if t_end and t_start is not None else None
    n, n_ok = len(df), len(ok)
    good = ok.filter((pl.col("ttft_ms") <= slo.ttft_ms) & (pl.col("tpot_ms") <= slo.tpot_ms))
    row: dict = {
        "n": n,
        "n_ok": n_ok,
        "fail_rate": (n - n_ok) / n if n else None,
        "window_s": window_s,
        "req_per_s": n_ok / window_s if window_s else None,
        "out_tok_per_s": ok["output_tokens"].sum() / window_s if window_s else None,
        "in_tok_per_s": ok["input_tokens_client"].sum() / window_s if window_s else None,
        "goodput_req_per_s": len(good) / window_s if window_s else None,
        "slo_attain": len(good) / n if n else None,
        "mean_input_tokens": ok["input_tokens_client"].mean(),
        "mean_output_tokens": ok["output_tokens"].mean(),
        "out_tokens_from_tokenizer": int((ok["output_token_source"] == "tokenizer").sum()),
    }
    if "cached_tokens_server" in ok.columns and ok["cached_tokens_server"].null_count() < n_ok:
        cached = ok["cached_tokens_server"].fill_null(0).sum()
        prompt = ok["input_tokens_server"].fill_null(0).sum()
        row["prefix_hit_rate"] = cached / prompt if prompt else None
    for m in ("ttft_ms", "tpot_ms", "e2e_ms"):
        row[f"{m}_p50"] = _pct(ok[m], 50)
        row[f"{m}_p95"] = _pct(ok[m], 95)
        row[f"{m}_p99"] = _pct(ok[m], 99) if n_ok >= MIN_N_P99 else None
        row[f"{m}_mean"] = ok[m].mean()
    return row


def summarize(records: pl.DataFrame, slo: SLO) -> pl.DataFrame:
    """One row per load point: mean/std across rounds of every round-level metric."""
    meas = records.filter(pl.col("phase") == "measure")
    rows = []
    for key, g in meas.group_by(LOAD_KEYS, maintain_order=True):
        per_round = [round_stats(r, slo) for _, r in g.group_by("round", maintain_order=True)]
        point = dict(zip(LOAD_KEYS, key, strict=True))
        point["rounds"] = len(per_round)
        for k in per_round[0]:
            vals = [r[k] for r in per_round if r[k] is not None]
            point[k] = float(np.mean(vals)) if vals else None
            if k.endswith(("_p50", "_p95", "_p99", "_per_s")) and len(vals) > 1:
                point[f"{k}_std"] = float(np.std(vals, ddof=1))
        rows.append(point)
    return pl.DataFrame(rows)
