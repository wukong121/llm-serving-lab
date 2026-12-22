"""Workload definitions (loaded from workloads/*.yaml) and request generators.

* `fixed`  – independent requests with a given input/output length; no shared prefix.
* `mixed`  – weighted mix of fixed components (e.g. long-prefill + short chat).
* `agent`  – multi-turn sessions. Sessions share a system prompt (tool definitions);
             history grows turn by turn with the model's actual replies. Sessions
             interleave, so the cache sees a realistic mix of shared and private prefixes.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, Field

from llmlab.client import ChatRequest
from llmlab.prompts import Tokenizer


class FixedSpec(BaseModel):
    kind: Literal["fixed"] = "fixed"
    name: str
    input_tokens: int
    output_tokens: int
    input_jitter: float = 0.0  # ±fraction, uniform


class MixComponent(BaseModel):
    weight: float
    input_tokens: int
    output_tokens: int


class MixedSpec(BaseModel):
    kind: Literal["mixed"] = "mixed"
    name: str
    components: list[MixComponent]


class AgentSpec(BaseModel):
    kind: Literal["agent"] = "agent"
    name: str
    shared_prefix_tokens: int = 6000  # system prompt + tool definitions
    num_prefixes: int = 1  # distinct agent apps (system prompts)
    turns: int = 6
    user_turn_tokens: int = 300  # new tokens per turn (tool result / user message)
    output_tokens: int = 200
    think_time_s: float = 0.0  # pause between turns inside a session


class QualitySpec(BaseModel):
    """Answer-quality check (see llmlab.quality); runs as a single unit in a campaign."""

    kind: Literal["quality"] = "quality"
    name: str
    dataset: str  # parquet path; may contain ${HF_HOME}
    n: int | None = None  # first n questions (None = all)
    concurrency: int = 32
    max_tokens: int = 1024


WorkloadSpec = Annotated[
    FixedSpec | MixedSpec | AgentSpec | QualitySpec, Field(discriminator="kind")
]


class WorkloadFile(BaseModel):
    workload: WorkloadSpec


def load_workload(path: str | Path) -> FixedSpec | MixedSpec | AgentSpec | QualitySpec:
    return WorkloadFile.model_validate(
        {"workload": yaml.safe_load(Path(path).read_text())}
    ).workload


def make_requests(
    spec: FixedSpec | MixedSpec, tok: Tokenizer, n: int, seed: int, prefix: str = "r"
) -> list[ChatRequest]:
    """Pre-build `n` independent requests (tokenization happens before timing starts)."""
    rng = random.Random(seed)
    out: list[ChatRequest] = []
    for i in range(n):
        if isinstance(spec, FixedSpec):
            isl, osl = spec.input_tokens, spec.output_tokens
            if spec.input_jitter:
                isl = int(isl * rng.uniform(1 - spec.input_jitter, 1 + spec.input_jitter))
        else:
            c = rng.choices(spec.components, weights=[c.weight for c in spec.components])[0]
            isl, osl = c.input_tokens, c.output_tokens
        messages, n_in = tok.user_prompt(isl, rng)
        out.append(ChatRequest(f"{prefix}{i:06d}", messages, osl, n_in))
    return out


class AgentSession:
    """One multi-turn conversation. Call `next_request()` / `observe_reply()` alternately."""

    def __init__(self, sid: str, system: str, spec: AgentSpec, tok: Tokenizer, rng: random.Random):
        self.sid, self.spec, self.tok, self.rng = sid, spec, tok, rng
        self.messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        self.turn = 0

    @property
    def done(self) -> bool:
        return self.turn >= self.spec.turns

    def next_request(self) -> ChatRequest:
        body = self.tok.random_text(self.spec.user_turn_tokens, self.rng)
        self.messages.append({"role": "user", "content": body})
        n_in = self.tok.count_chat(self.messages)
        return ChatRequest(
            f"{self.sid}-t{self.turn:02d}",
            list(self.messages),
            self.spec.output_tokens,
            n_in,
            session_id=self.sid,
            turn=self.turn,
        )

    def observe_reply(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})
        self.turn += 1


def make_system_prompts(spec: AgentSpec, tok: Tokenizer, seed: int) -> list[str]:
    rng = random.Random(seed ^ 0xA6E17)
    prompts = []
    for p in range(spec.num_prefixes):
        header = (
            f"You are agent #{p}, an autonomous assistant that plans and calls tools. "
            "Tool definitions and operating rules follow.\n"
        )
        filler = spec.shared_prefix_tokens - tok.count_text(header)
        prompts.append(header + tok.random_text(max(1, filler), rng))
    return prompts


def make_sessions(
    spec: AgentSpec, tok: Tokenizer, n: int, seed: int, session_seed: int, prefix: str = "s"
) -> list[AgentSession]:
    """`seed` fixes the shared system prompts (same across rounds, so the shared prefix can be
    warm); `session_seed` fixes per-session content and MUST differ between rounds, otherwise a
    round would hit KV cache left by the identical sessions of the previous round."""
    systems = make_system_prompts(spec, tok, seed)
    return [
        AgentSession(
            f"{prefix}{i:04d}",
            systems[i % len(systems)],
            spec,
            tok,
            random.Random(session_seed * 1_000_003 + i),
        )
        for i in range(n)
    ]
