import os
import random
from pathlib import Path

import pytest

MODEL = "Qwen/Qwen3-8B"
hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
pytestmark = pytest.mark.skipif(
    not (hub / "models--Qwen--Qwen3-8B").exists(), reason="Qwen3-8B tokenizer not in local HF cache"
)


@pytest.fixture(scope="module")
def tok():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from llmlab.prompts import Tokenizer

    return Tokenizer(MODEL)


@pytest.mark.parametrize("n", [16, 256, 8192])
def test_random_text_exact(tok, n):
    assert tok.count_text(tok.random_text(n, random.Random(n))) == n


@pytest.mark.parametrize("n", [256, 8192])
def test_user_prompt_templated_length(tok, n):
    msgs, counted = tok.user_prompt(n, random.Random(0))
    assert abs(counted - n) <= 2
    assert counted == tok.count_chat(msgs)


def test_prompts_do_not_share_prefix(tok):
    from llmlab.workloads import FixedSpec, make_requests

    reqs = make_requests(FixedSpec(name="x", input_tokens=512, output_tokens=8), tok, 20, seed=3)
    heads = {tuple(tok.chat_ids(r.messages)[:24]) for r in reqs}
    assert len(heads) == 20  # no two prompts share even a 16-token KV block beyond the template


def test_agent_sessions_share_system_prefix(tok):
    from llmlab.workloads import AgentSpec, make_sessions

    spec = AgentSpec(name="a", shared_prefix_tokens=1000, turns=2, user_turn_tokens=50)
    s1, s2 = make_sessions(spec, tok, 2, seed=1, session_seed=10)
    r1, r2 = s1.next_request(), s2.next_request()
    assert r1.messages[0] == r2.messages[0]
    assert r1.messages[1] != r2.messages[1]
    assert 1000 <= r1.input_tokens_client <= 1100
    s1.observe_reply("ok " * 10)
    r1b = s1.next_request()
    assert r1b.turn == 1 and r1b.input_tokens_client > r1.input_tokens_client


def test_agent_rounds_differ_but_share_system(tok):
    from llmlab.workloads import AgentSpec, make_sessions

    spec = AgentSpec(name="a", shared_prefix_tokens=500, turns=1, user_turn_tokens=50)
    a = make_sessions(spec, tok, 1, seed=1, session_seed=100)[0].next_request()
    b = make_sessions(spec, tok, 1, seed=1, session_seed=101)[0].next_request()
    assert a.messages[0] == b.messages[0]  # shared system prompt
    assert a.messages[1] != b.messages[1]  # different user turn → no cross-round cache hits


def test_same_seed_different_workloads_do_not_overlap(tok):
    """Regression: chat-short and rag-long used to share leading words for equal seeds."""
    import zlib

    from llmlab.workloads import FixedSpec, make_requests

    short = FixedSpec(name="chat-short", input_tokens=256, output_tokens=8)
    long = FixedSpec(name="rag-long", input_tokens=2048, output_tokens=8)
    salt = lambda s: zlib.crc32(s.name.encode()) * 1_000_003  # noqa: E731 — mirrors runner
    a = tok.chat_ids(make_requests(short, tok, 1, salt(short) + 1)[0].messages)
    b = tok.chat_ids(make_requests(long, tok, 1, salt(long) + 1)[0].messages)
    common = next(i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y)
    assert common <= 4  # only the chat-template head
