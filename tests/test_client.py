import time

import polars as pl
import pytest

from llmlab.client import ChatRequest, EndpointConfig, send_chat
from llmlab.loadgen import make_session, run_closed, run_open
from llmlab.metrics import SLO, summarize
from llmlab.records import OutputTokenSource, Status
from tests.mock_server import TPOT_S, TTFT_S, MockServer


@pytest.fixture(scope="module")
def server():
    with MockServer() as s:
        yield s


def req(i: int = 0, n: int = 20) -> ChatRequest:
    return ChatRequest(f"r{i}", [{"role": "user", "content": "hello world"}], n, 10)


BASE = {"run_id": "t", "phase": "measure", "round": 0, "mode": "closed"}


async def one(server, model: str, n: int = 20, count_tokens=None):
    ep = EndpointConfig(base_url=server.url, model=model, timeout_s=10)
    async with make_session(1) as http:
        return await send_chat(
            http,
            ep,
            req(n=n),
            t0_ns=time.perf_counter_ns(),
            record_base=BASE,
            count_tokens=count_tokens,
        )


async def test_ok_timing(server):
    rec, text = await one(server, "mock", n=20)
    assert rec.status == Status.OK
    assert rec.output_tokens == 20 and rec.output_token_source == OutputTokenSource.USAGE
    assert rec.input_tokens_server == 2
    assert len(rec.chunk_times_ns) == 20
    assert TTFT_S * 1e3 <= rec.ttft_ms < TTFT_S * 1e3 + 40
    assert TPOT_S * 1e3 * 0.9 <= rec.tpot_ms < TPOT_S * 1e3 + 5
    assert rec.e2e_ms > rec.ttft_ms
    assert text.startswith(" tok0")


async def test_no_usage_falls_back_and_flags(server):
    rec, _ = await one(server, "mock-nousage", n=8, count_tokens=lambda t: len(t.split()))
    assert rec.status == Status.OK
    assert rec.output_tokens == 8
    assert rec.output_token_source == OutputTokenSource.TOKENIZER


async def test_no_usage_without_counter_stays_unknown(server):
    rec, _ = await one(server, "mock-nousage", n=8)
    assert rec.output_tokens is None and rec.tpot_ms is None
    assert rec.ttft_ms is not None


@pytest.mark.parametrize(
    ("model", "status"),
    [
        ("mock-500", Status.HTTP_ERROR),
        ("mock-drop", Status.STREAM_ERROR),
        ("mock-error", Status.STREAM_ERROR),
        ("mock-empty", Status.NO_TOKENS),
    ],
)
async def test_failures_are_recorded_not_faked(server, model, status):
    rec, _ = await one(server, model)
    assert rec.status == status
    assert rec.e2e_ms is None and rec.tpot_ms is None
    if model in ("mock-500", "mock-empty"):
        assert rec.ttft_ms is None  # never synthesized


async def test_timeout(server):
    ep = EndpointConfig(base_url=server.url, model="mock", timeout_s=0.02)
    async with make_session(1) as http:
        rec, _ = await send_chat(http, ep, req(), t0_ns=time.perf_counter_ns(), record_base=BASE)
    assert rec.status == Status.TIMEOUT and rec.ttft_ms is None


async def test_closed_loop_mixed_failures_counted(server):
    ok = EndpointConfig(base_url=server.url, model="mock", timeout_s=10)
    bad = EndpointConfig(base_url=server.url, model="mock-500", timeout_s=10)
    t0 = time.perf_counter_ns()
    async with make_session(8) as http:
        a = await run_closed(http, ok, [req(i, 5) for i in range(30)], 8, t0_ns=t0, base=BASE)
        b = await run_closed(http, bad, [req(i, 5) for i in range(10)], 8, t0_ns=t0, base=BASE)
    df = pl.DataFrame([r.model_dump(mode="json") for r in a + b])
    s = summarize(df, SLO(ttft_ms=1000, tpot_ms=50)).row(0, named=True)
    assert s["n"] == 40 and s["n_ok"] == 30
    assert s["fail_rate"] == pytest.approx(0.25)
    assert s["out_tok_per_s"] > 0 and s["goodput_req_per_s"] > 0


async def test_open_loop_respects_schedule(server):
    ep = EndpointConfig(base_url=server.url, model="mock", timeout_s=10)
    t0 = time.perf_counter_ns()
    async with make_session(1) as http:
        recs = await run_open(
            http, ep, [req(i, 2) for i in range(40)], 200.0, seed=1, t0_ns=t0, base=BASE
        )
    assert all(r.status == Status.OK for r in recs)
    lag_ms = [(r.t_send_ns - r.t_scheduled_ns) / 1e6 for r in recs]
    assert max(lag_ms) < 20
