"""1D: Nsight Systems timelines of vLLM (Qwen3-32B-FP8) for a few representative load points.

For every scenario:
  1. start the engine Pod wrapped in `nsys profile --capture-range=cudaProfilerApi`
  2. warm up, then POST /start_profile, run a short fixed load, POST /stop_profile
  3. delete the Pod gracefully so nsys writes /data/llmlab-profiles/<name>.nsys-rep
  4. export kernel / CUDA API summaries with `nsys stats` (CSV next to the report)
Idempotent: scenarios whose .nsys-rep exists are skipped. Needs an open window
(scripts/k8s-window.sh start) because it binds /data/tools into kube1.

    uv run python scripts/profile_1d.py
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from llmlab import k8s  # noqa: E402
from llmlab.client import EndpointConfig  # noqa: E402
from llmlab.loadgen import make_session, run_closed  # noqa: E402
from llmlab.prompts import Tokenizer  # noqa: E402
from llmlab.workloads import load_workload, make_requests  # noqa: E402

PROFILES = Path("/data/llmlab-profiles")
HOST_NSYS = "/data/tools/nsys-2026.6.1/opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64/nsys"
MODEL = "Qwen/Qwen3-32B-FP8"
POD = "llmlab-vllm"
BASE = "http://localhost:8000"

# name, workload, concurrency, number of measured requests inside the capture window
SCENARIOS = [
    ("vllm-fp8_chat_c1", "chat-short", 1, 2),
    ("vllm-fp8_chat_c64", "chat-short", 64, 64),
    ("vllm-fp8_rag_c1", "rag-long", 1, 2),
]


def post(path: str) -> None:
    req = urllib.request.Request(
        BASE + path, method="POST", data=b"{}", headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        assert r.status < 300, r.status


async def drive(tok: Tokenizer, wl: str, conc: int, n: int, seed: int) -> None:
    ep = EndpointConfig(base_url=BASE, model=MODEL, timeout_s=900)
    spec = load_workload(REPO / "workloads" / f"{wl}.yaml")
    warm = make_requests(spec, tok, max(conc, 4), seed, "w")
    meas = make_requests(spec, tok, n, seed + 1, "m")
    t0 = time.perf_counter_ns()
    base = {"run_id": "profile", "phase": "x", "round": 0}
    async with make_session(conc) as http:
        await run_closed(http, ep, warm, conc, t0_ns=t0, base=base)
        await asyncio.to_thread(post, "/start_profile")
        recs = await run_closed(http, ep, meas, conc, t0_ns=t0, base=base)
        await asyncio.to_thread(post, "/stop_profile")
    ok = sum(r.status == "ok" for r in recs)
    print(f"  measured {ok}/{len(recs)} ok", flush=True)


def _report(name: str) -> Path | None:
    """nsys with --capture-range-end=repeat names reports <name>.<n>.nsys-rep."""
    reps = sorted(PROFILES.glob(f"{name}.nsys-rep")) + sorted(PROFILES.glob(f"{name}.*.nsys-rep"))
    return reps[0] if reps else None


def stats(rep: Path) -> None:
    for report in ("cuda_gpu_kern_sum", "cuda_api_sum"):
        r = subprocess.run(
            [
                HOST_NSYS,
                "stats",
                "--force-export=true",
                "--report",
                report,
                "--format",
                "csv",
                "--output",
                str(rep.with_suffix("")),
                str(rep),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:  # do not fail silently (seen once; manual re-run worked)
            print(f"  nsys stats {report} failed rc={r.returncode}: {r.stderr[-500:]}", flush=True)


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tok = Tokenizer(MODEL, k8s.model_revision(MODEL))
    for i, (name, wl, conc, n) in enumerate(SCENARIOS):
        rep = _report(name)
        if rep is not None:
            print(f"{name}: exists, skipped")
            continue
        print(f"{name}: starting nsys-wrapped engine", flush=True)
        k8s.up(
            POD,
            "vllm",
            MODEL,
            8000,
            1,
            ["--max-model-len", "16384", "--enable-prompt-tokens-details"],
            nsys_output=name,
        )
        try:
            asyncio.run(drive(tok, wl, conc, n, seed=4242 + i))
        finally:
            k8s.down(POD, "900s")  # graceful: nsys finalizes the report on exit
        for _ in range(120):
            if rep.exists():
                break
            time.sleep(5)
        print(
            f"  report: {rep} ({rep.stat().st_size / 1e6:.0f} MB)"
            if rep.exists()
            else "  report missing!",
            flush=True,
        )
        if rep.exists():
            stats(rep)


if __name__ == "__main__":
    main()
