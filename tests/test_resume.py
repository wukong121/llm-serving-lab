"""Interrupt / resume behaviour of runs and campaigns (mock server, real tokenizer)."""

import json
import os
from pathlib import Path

import polars as pl
import pytest
import yaml

from llmlab.client import EndpointConfig
from llmlab.runner import RunConfig, RunInterrupted, run, run_status
from tests.mock_server import MockServer

hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
pytestmark = pytest.mark.skipif(
    not (hub / "models--Qwen--Qwen3-8B").exists(), reason="Qwen3-8B tokenizer not in local HF cache"
)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
REPO = Path(__file__).resolve().parents[1]
WL = REPO / "workloads" / "smoke.yaml"


@pytest.fixture(scope="module")
def server():
    with MockServer() as s:
        yield s


def cfg(server, tmp: Path, run_id: str, **kw) -> RunConfig:
    base = dict(
        run_id=run_id,
        out_dir=tmp,
        endpoint=EndpointConfig(base_url=server.url, model="mock", timeout_s=10),
        tokenizer="Qwen/Qwen3-8B",
        workload_path=WL,
        concurrency=[2, 4],
        rounds=3,
        requests_per_round=8,
        warmup=2,
    )
    return RunConfig(**{**base, **kw})


def stop_after(n: int):
    calls = {"n": 0}

    def f() -> bool:
        calls["n"] += 1
        return calls["n"] > n

    return f


def measured(out: Path) -> pl.DataFrame:
    df = pl.read_parquet(out / "requests.parquet").filter(pl.col("phase") == "measure")
    return df.sort("request_id").select("request_id", "concurrency", "round", "input_tokens_client")


async def test_interrupt_then_resume_equals_full_run(server, tmp_path):
    full = await run(cfg(server, tmp_path, "full"))

    c = cfg(server, tmp_path, "partial")
    with pytest.raises(RunInterrupted):
        await run(c, should_stop=stop_after(3))  # warmup + 2 rounds of point 0
    st = run_status(tmp_path / "partial")
    assert st["done_units"] == 2 and st["total_units"] == 6 and not st["complete"]
    assert not (tmp_path / "partial" / "requests.parquet").exists()

    with pytest.raises(RunInterrupted):
        await run(c, resume=True, should_stop=stop_after(3))
    resumed = await run(c, resume=True)

    assert run_status(resumed)["complete"]
    a, b = measured(full), measured(resumed)
    assert a.equals(b)  # identical measured requests, each exactly once
    assert b["request_id"].n_unique() == len(b) == 6 * 8

    state = json.loads((resumed / "state.json").read_text())
    assert [s["status"] for s in state["sessions"]] == ["stopped", "stopped", "ok"]
    warm = pl.read_parquet(resumed / "requests.parquet").filter(pl.col("phase") == "warmup")
    assert set(warm["session"].unique()) == {0, 1, 2}  # warm-up repeated in each session
    summary = pl.read_csv(resumed / "summary.csv")
    assert summary["rounds"].to_list() == [3, 3]


async def test_resume_refuses_changed_config(server, tmp_path):
    with pytest.raises(RunInterrupted):
        await run(cfg(server, tmp_path, "x"), should_stop=stop_after(1))
    with pytest.raises(ValueError, match="fingerprint"):
        await run(cfg(server, tmp_path, "x", rounds=5), resume=True)
    with pytest.raises(FileExistsError):
        await run(cfg(server, tmp_path, "x"))


async def test_campaign_skips_finished_work(server, tmp_path):
    from llmlab.campaign import Campaign, run_campaign

    marker = tmp_path / "launches.txt"
    spec = {
        "name": "t",
        "out_dir": str(tmp_path),
        "defaults": {"rounds": 2, "requests_per_round": 4, "warmup": 1},
        "jobs": [
            {
                "id": "mock",
                "server": {
                    "launch": ["sh", "-c", f"echo up >> {marker}"],
                    "container": "llmlab-test-does-not-exist",
                    "model": "mock",
                    "base_url": server.url,
                    "tokenizer": "Qwen/Qwen3-8B",
                },
                "benchmarks": [
                    {"workload": str(WL), "concurrency": [1, 2]},
                    {
                        "workload": str(WL),
                        "id": "smoke-cold",
                        "concurrency": [2],
                        "restart_server": True,
                    },
                ],
            }
        ],
    }
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(spec))
    c = Campaign.load(path)

    assert await run_campaign(c, deadline=0) is False  # deadline already passed → no work
    assert not marker.exists()

    assert await run_campaign(c) is True
    assert marker.read_text().count("up") == 2  # initial start + restart_server
    assert (tmp_path / "t__mock__smoke_closed" / "summary.csv").exists()

    assert await run_campaign(c) is True  # everything done → server never started again
    assert marker.read_text().count("up") == 2


async def test_campaign_per_round_restart_and_no_warmup(server, tmp_path):
    from llmlab.campaign import Campaign, run_campaign

    marker = tmp_path / "launches.txt"
    spec = {
        "name": "cold",
        "out_dir": str(tmp_path),
        "jobs": [
            {
                "id": "mock",
                "server": {
                    "launch": ["sh", "-c", f"echo up >> {marker}"],
                    "container": "llmlab-test-does-not-exist",
                    "model": "mock",
                    "base_url": server.url,
                    "tokenizer": "Qwen/Qwen3-8B",
                },
                "benchmarks": [
                    {
                        "workload": str(WL),
                        "concurrency": [1],
                        "rounds": 3,
                        "requests_per_round": 2,
                        "warmup": 0,
                        "restart_server": "per_round",
                    },
                ],
            }
        ],
    }
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(spec))
    assert await run_campaign(Campaign.load(path)) is True
    assert marker.read_text().count("up") == 3  # one fresh server per measured round
    df = pl.read_parquet(tmp_path / "cold__mock__smoke_closed" / "requests.parquet")
    assert set(df["phase"].unique()) == {"measure"}  # warmup: 0 really means no warm-up


async def test_power_loss_debris_is_recovered(server, tmp_path):
    """Simulate what a power cut can leave behind and check the resumed run equals a clean one."""
    full = await run(cfg(server, tmp_path, "clean"))

    c = cfg(server, tmp_path, "crash")
    with pytest.raises(RunInterrupted):
        await run(c, should_stop=stop_after(4))  # warmup + 3 rounds of point 0 → 3 units
    out = tmp_path / "crash"
    units = out / "units"
    # 1) a unit file torn mid-write (bypassing the atomic path) and a leftover temp file
    torn = units / "p00_c2_r1.parquet"
    torn.write_bytes(torn.read_bytes()[:100])
    (units / "p01_c4_r0.parquet.tmp").write_bytes(b"partial")
    # 2) the session was still "running" when the machine died; state.json is garbage
    st = json.loads((out / "state.json").read_text())
    st["sessions"][-1]["status"] = "running"
    (out / "state.json").write_text(json.dumps(st))
    (out / "state.json").write_text('{"fingerprint": "tru')  # torn json

    resumed = await run(c, resume=True)

    assert measured(full).equals(measured(resumed))  # torn unit re-measured, nothing duplicated
    assert list(units.glob("*.corrupt-*"))  # bad file kept aside for inspection, not deleted
    state = json.loads((resumed / "state.json").read_text())
    assert state["complete"] and "rebuilt_unix" in state
    assert "p00_c2_r1" in state["sessions"][-1]["quarantined_units"]


async def test_crashed_session_is_labelled(server, tmp_path):
    c = cfg(server, tmp_path, "lbl")
    with pytest.raises(RunInterrupted):
        await run(c, should_stop=stop_after(2))
    out = tmp_path / "lbl"
    st = json.loads((out / "state.json").read_text())
    st["sessions"][-1]["status"] = "running"  # as if killed by power loss
    (out / "state.json").write_text(json.dumps(st))
    await run(c, resume=True)
    st = json.loads((out / "state.json").read_text())
    assert [s["status"] for s in st["sessions"]] == ["crashed", "ok"]
