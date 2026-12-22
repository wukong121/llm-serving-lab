"""Simple roofline bounds for Qwen3-32B on one H100 NVL (stage 1, 1D).

Decode (one step for a batch of B requests, each with context L tokens) must at least read
every weight once and each request's KV cache:
    bytes_step = W_read + B * L * kv_bytes_per_token
    t_step    >= bytes_step / HBM_BW                     (memory bound)
    t_step    >= 2 * N_active * B / PEAK_FLOPS             (compute bound, ignores attention)
TPOT ≈ t_step for every request in the batch (continuous batching, decode-only steps).

Prefill of P tokens: t >= 2 * N_active * P / PEAK + attention, normally compute bound.

Sources: H100 NVL spec sheet (3.9 TB/s; FP8 3,341 / BF16 1,671 TFLOPS *with sparsity* →
dense = half); Qwen3-32B config (64 layers, 8 KV heads × 128 dim); checkpoint sizes on disk.
"""

from __future__ import annotations

from dataclasses import dataclass

HBM_BW = 3.9e12  # B/s
PEAK_DENSE = {"fp8": 3341e12 / 2, "bf16": 1671e12 / 2}  # FLOP/s, dense tensor core

LAYERS, KV_HEADS, HEAD_DIM, HIDDEN, VOCAB = 64, 8, 128, 5120, 151936
EMBED_BYTES_BF16 = VOCAB * HIDDEN * 2  # input embedding: looked up, not streamed per step
CHECKPOINT_BYTES = {"fp8": 34.34e9, "bf16": 65.53e9}  # du -sb of the pinned snapshots
N_PARAMS = 32.8e9  # Qwen3-32B total params (incl. embeddings and lm_head)
N_ACTIVE = N_PARAMS - VOCAB * HIDDEN  # params touched by matmuls per token


def kv_bytes_per_token(kv_dtype: str) -> int:
    return 2 * LAYERS * KV_HEADS * HEAD_DIM * (1 if kv_dtype == "fp8" else 2)


@dataclass
class Config:
    weights: str  # "fp8" | "bf16"
    kv: str  # "fp8" | "bf16"

    @property
    def w_read(self) -> float:
        return CHECKPOINT_BYTES[self.weights] - EMBED_BYTES_BF16

    def tpot_floor_ms(self, batch: int, ctx: float) -> float:
        mem = (self.w_read + batch * ctx * kv_bytes_per_token(self.kv)) / HBM_BW
        comp = 2 * N_ACTIVE * batch / PEAK_DENSE[self.weights]
        return 1e3 * max(mem, comp)

    def prefill_floor_ms(self, tokens: int) -> float:
        lin = 2 * N_ACTIVE * tokens
        attn = 2 * 2 * LAYERS * HIDDEN * tokens * tokens / 2  # causal QK^T + PV, ≈ half
        return 1e3 * (lin + attn) / PEAK_DENSE[self.weights]

    def ridge_batch(self) -> float:
        """Batch size where decode turns compute bound (ignoring KV reads)."""
        return self.w_read / HBM_BW / (2 * N_ACTIVE / PEAK_DENSE[self.weights])


CONFIGS = {
    "vllm-fp8": Config("fp8", "bf16"),
    "vllm-fp8-kv8": Config("fp8", "fp8"),
    "vllm-bf16": Config("bf16", "bf16"),
}

if __name__ == "__main__":
    for name, c in CONFIGS.items():
        print(
            f"{name:13s} W_read {c.w_read / 1e9:5.1f} GB | TPOT floor c=1 "
            f"{c.tpot_floor_ms(1, 384):5.2f} ms, c=64 {c.tpot_floor_ms(64, 384):5.2f} ms | "
            f"prefill 8k floor {c.prefill_floor_ms(8192):6.1f} ms | ridge batch "
            f"{c.ridge_batch():5.0f} | KV/token {kv_bytes_per_token(c.kv) / 1024:.0f} KiB"
        )
