import os
from pathlib import Path

import polars as pl
import pytest

from llmlab.telemetry import parse_prom

TEXT = """# HELP DCGM_FI_PROF_DRAM_ACTIVE x
DCGM_FI_PROF_DRAM_ACTIVE{gpu="0",UUID="GPU-aaa",device="nvidia0"} 0.75
DCGM_FI_DEV_POWER_USAGE{gpu="1",UUID="GPU-bbb"} 312.5
vllm:num_requests_waiting{model_name="m"} 4
vllm:time_to_first_token_seconds_bucket{le="0.1"} 7
vllm:time_to_first_token_seconds_sum 12.5
"""


def test_parse_prom_keeps_gauges_drops_histograms():
    rows = parse_prom(TEXT, "x", 1.0)
    names = {r[2] for r in rows}
    assert names == {
        "DCGM_FI_PROF_DRAM_ACTIVE",
        "DCGM_FI_DEV_POWER_USAGE",
        "vllm:num_requests_waiting",
    }
    assert rows[0][1:] == ("x", "DCGM_FI_PROF_DRAM_ACTIVE", "GPU-aaa", 0.75)
    only_dcgm = parse_prom(TEXT, "dcgm", 1.0, ("DCGM_FI_",))
    assert {r[2] for r in only_dcgm} == {"DCGM_FI_PROF_DRAM_ACTIVE", "DCGM_FI_DEV_POWER_USAGE"}


hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"


@pytest.mark.skipif(not (hub / "models--Qwen--Qwen3-8B").exists(), reason="no tokenizer")
async def test_run_writes_telemetry(tmp_path):
    from llmlab.client import EndpointConfig
    from llmlab.runner import RunConfig, run
    from tests.mock_server import MockServer

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with MockServer() as s:
        cfg = RunConfig(
            run_id="t",
            out_dir=tmp_path,
            tokenizer="Qwen/Qwen3-8B",
            endpoint=EndpointConfig(base_url=s.url, model="mock", timeout_s=10),
            workload_path=Path(__file__).resolve().parents[1] / "workloads" / "smoke.yaml",
            concurrency=[2],
            rounds=2,
            requests_per_round=40,
            warmup=1,
            dcgm_metrics_url=f"{s.url}/metrics",
            engine_metrics=True,
        )
        out = await run(cfg)
    t = pl.read_parquet(out / "telemetry.parquet")
    assert set(t["source"].unique()) == {"dcgm", "engine"}
    assert "vllm:num_requests_running" in t["metric"].to_list()
    assert t.filter(pl.col("source") == "dcgm")["gpu"].unique().to_list() == ["GPU-x"]
    # telemetry fields do not change the fingerprint (resume compatibility)
    assert cfg.fingerprint() == cfg.model_copy(update={"dcgm_metrics_url": None}).fingerprint()
