"""Answer-quality check for precision comparisons (GSM8K exact match, greedy decoding).

Not a full evaluation — a guard that a cheaper precision (FP8 weights / FP8 KV cache) does not
silently lose accuracy. Every question is sent once (temperature 0, thinking disabled, no
ignore_eos), the last number is extracted and compared with the reference. Results:
    <run>/quality.parquet  per question: id, gold, pred, correct, finish_reason, tokens, text
    <run>/quality.json     accuracy with a Wilson 95 % interval
Paired comparison between two runs: `compare()` (McNemar exact test on discordant questions).
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from pathlib import Path

import aiohttp
import polars as pl

from llmlab.client import EndpointConfig

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
PROMPT = (
    "Solve the following math problem. Reason step by step, then give the final answer "
    "on the last line in the form '#### <number>'.\n\n{question}"
)


def extract(text: str) -> str | None:
    tail = text.split("####")[-1] if "####" in text else text
    nums = _NUM.findall(tail)
    if not nums:
        return None
    v = nums[0] if "####" in text else nums[-1]
    v = v.replace(",", "").rstrip(".")
    try:
        f = float(v)
    except ValueError:
        return None
    return str(int(f)) if f == int(f) else str(f)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


async def _ask(http, ep: EndpointConfig, q: str, max_tokens: int) -> dict:
    body = {
        "model": ep.model,
        "messages": [{"role": "user", "content": PROMPT.format(question=q)}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": ep.seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    for attempt in range(3):
        try:
            async with http.post(
                ep.url, json=body, timeout=aiohttp.ClientTimeout(total=ep.timeout_s)
            ) as r:
                if r.status == 200:
                    j = await r.json()
                    ch = j["choices"][0]
                    return {
                        "text": ch["message"].get("content") or "",
                        "finish_reason": ch.get("finish_reason"),
                        "completion_tokens": j.get("usage", {}).get("completion_tokens"),
                    }
                err = f"http {r.status}"
        except (aiohttp.ClientError, TimeoutError) as e:
            err = f"{type(e).__name__}"
        await asyncio.sleep(2 * (attempt + 1))
    return {"text": "", "finish_reason": None, "completion_tokens": None, "error": err}


async def run_quality(
    out: Path,
    ep: EndpointConfig,
    dataset: Path,
    n: int | None,
    concurrency: int = 32,
    max_tokens: int = 1024,
) -> dict:
    """Idempotent: if quality.json exists the stored result is returned."""
    if (out / "quality.json").exists():
        return json.loads((out / "quality.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    ds = pl.read_parquet(dataset)
    if n:
        ds = ds.head(n)
    golds = [extract(a) for a in ds["answer"]]
    sem = asyncio.Semaphore(concurrency)
    t0 = time.time()
    async with aiohttp.ClientSession() as http:

        async def one(q):
            async with sem:
                return await _ask(http, ep, q, max_tokens)

        res = await asyncio.gather(*(one(q) for q in ds["question"]))
    rows = []
    for i, (g, r) in enumerate(zip(golds, res, strict=True)):
        pred = extract(r["text"])
        rows.append(
            {
                "id": i,
                "gold": g,
                "pred": pred,
                "correct": pred is not None and pred == g,
                "finish_reason": r["finish_reason"],
                "completion_tokens": r["completion_tokens"],
                "error": r.get("error"),
                "text": r["text"],
            }
        )
    df = pl.DataFrame(rows)
    df.write_parquet(out / "quality.parquet")
    k, m = int(df["correct"].sum()), df.height
    lo, hi = wilson(k, m)
    summary = {
        "dataset": str(dataset),
        "n": m,
        "correct": k,
        "accuracy": k / m,
        "ci95": [lo, hi],
        "errors": int(df["error"].is_not_null().sum()),
        "truncated": int((df["finish_reason"] == "length").sum()),
        "model": ep.model,
        "max_tokens": max_tokens,
        "seconds": time.time() - t0,
    }
    (out / "quality.json").write_text(json.dumps(summary, indent=2))
    return summary


def compare(a: Path, b: Path) -> dict:
    """McNemar exact (two-sided binomial) test on questions where exactly one run is correct."""
    x = pl.read_parquet(a / "quality.parquet").select("id", pl.col("correct").alias("a"))
    y = pl.read_parquet(b / "quality.parquet").select("id", pl.col("correct").alias("b"))
    j = x.join(y, on="id")
    b10 = int((j["a"] & ~j["b"]).sum())
    b01 = int((~j["a"] & j["b"]).sum())
    nd = b10 + b01
    k = min(b10, b01)
    p = min(1.0, 2 * sum(math.comb(nd, i) for i in range(k + 1)) / 2**nd) if nd else 1.0
    return {
        "n": j.height,
        "only_a_correct": b10,
        "only_b_correct": b01,
        "p_value": p,
        "acc_a": float(j["a"].mean()),
        "acc_b": float(j["b"].mean()),
    }
