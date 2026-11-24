"""Per-request measurement record.

Every request produces exactly one record, success or not. Timestamps are
`time.perf_counter_ns()` values relative to the run start, so they share a
monotonic clock with each other but not with wall time; `run_start_unix` in
the manifest maps them back to wall time for alignment with DCGM/Prometheus.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Status(StrEnum):
    OK = "ok"
    HTTP_ERROR = "http_error"  # non-2xx response
    STREAM_ERROR = "stream_error"  # connection dropped / malformed SSE / server error event
    TIMEOUT = "timeout"
    NO_TOKENS = "no_tokens"  # 2xx and stream finished, but no output token observed


class OutputTokenSource(StrEnum):
    USAGE = "usage"  # completion_tokens reported by the server
    TOKENIZER = "tokenizer"  # server sent no usage; re-counted locally (flagged)
    NONE = "none"


class RequestRecord(BaseModel):
    # identity
    run_id: str
    phase: str  # "warmup" | "measure"
    round: int
    request_id: str
    session_id: str | None = None  # agent-multiturn only
    turn: int | None = None

    # load point
    mode: str  # "closed" | "open" | "session"
    concurrency: int | None = None
    target_qps: float | None = None

    # timing (ns since run start). None = not observed. Never synthesized.
    t_scheduled_ns: int | None = None  # open loop: intended send time
    t_send_ns: int
    t_first_token_ns: int | None = None
    t_end_ns: int | None = None
    chunk_times_ns: list[int] = Field(default_factory=list)  # arrival of each content chunk

    # tokens
    input_tokens_client: int  # tokenizer + chat template on the client
    input_tokens_server: int | None = None  # usage.prompt_tokens
    cached_tokens_server: int | None = None  # usage.prompt_tokens_details.cached_tokens
    output_tokens: int | None = None
    output_token_source: OutputTokenSource = OutputTokenSource.NONE
    max_tokens: int

    # outcome
    status: Status
    http_status: int | None = None
    error: str | None = None
    finish_reason: str | None = None

    # derived (filled in by `finalize`)
    ttft_ms: float | None = None
    e2e_ms: float | None = None
    tpot_ms: float | None = None  # (E2E - TTFT) / (output_tokens - 1)

    def finalize(self) -> RequestRecord:
        if self.t_first_token_ns is not None:
            self.ttft_ms = (self.t_first_token_ns - self.t_send_ns) / 1e6
        if self.t_end_ns is not None and self.status == Status.OK:
            self.e2e_ms = (self.t_end_ns - self.t_send_ns) / 1e6
            if self.ttft_ms is not None and self.output_tokens and self.output_tokens > 1:
                self.tpot_ms = (self.e2e_ms - self.ttft_ms) / (self.output_tokens - 1)
        return self
