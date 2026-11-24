# Engine preflight — Qwen3-32B-FP8 on 1 × H100 NVL (2026-11-24)

Startup and API-compatibility checks only; no performance numbers here.

| Engine | Image (digest) | Startup (cold / warm cache) | KV cache capacity | Notes |
|---|---|---|---|---|
| vLLM v0.34.0, FLASH_ATTN | `vllm/vllm-openai@sha256:20fdb089…ce1` | 290 s / – | 221,696 tokens | "auto" backend selects FLASH_ATTN (same KV capacity); FP8 GEMM: FlashInferFp8DeepGEMM; chunked prefill on, `max_num_batched_tokens=8192`, prefix caching on |
| vLLM v0.34.0, FLASHINFER | same | 235 s / 65 s | 218,112 tokens | torch.compile cache persisted in `/data/cache/vllm` |
| SGLang v0.5.23 | `lmsysorg/sglang@sha256:f832b5c3…12f1f` | 285 s | 192,337 tokens | default attention backend `fa3`; `chunked_prefill_size=8192`; prefill CUDA-graph capture ≈ 240 s |
| TensorRT-LLM 1.3.0 (PyTorch backend, `trtllm-serve`) | `nvcr.io/nvidia/tensorrt-llm/release@sha256:bb9a0c29…dfbf` | 135 s / 75 s | 210,784 tokens | `max_num_tokens=8192`, `max_batch_size=2048`, `tokens_per_block=32`, block reuse + partial reuse on; **chunked prefill off by default**; telemetry disabled |

All engines with Qwen3-32B-FP8 (revision `aa55da1e…`) and `max_seq_len`/context 16384:

- answer a sanity prompt correctly (17 × 23 = 391);
- accept `ignore_eos`, `chat_template_kwargs.enable_thinking=false`, `stream_options.include_usage`;
- return output lengths exactly equal to `max_tokens`, from `usage`;
- client-side templated input token count == server `usage.prompt_tokens` for every request;
- return `usage.prompt_tokens_details.cached_tokens` (vLLM needs `--enable-prompt-tokens-details`,
  SGLang `--enable-cache-report`).

- **Concurrent cold-start sharing.** In cold rounds, vLLM's second session already reused the
  system prompt computed by the first (in flight at the same time); SGLang and TRT-LLM did not.
  This is an engine behaviour to report, not a measurement artefact.
- **Bug found by the preflight (fixed):** different workloads with equal seeds produced prompts with
  identical leading words, so `rag-long` hit ~250 tokens cached by the preceding `chat-short` on the
  same server. Seeds now include the workload name (regression test in `tests/test_prompts.py`).

## Differences that affect methodology

- **Prefix-cache granularity.** SGLang (radix, page size 1) and TRT-LLM (partial block reuse)
  reuse at token granularity, so unrelated random prompts still share the 3-token chat-template
  head (`cached_tokens = 3`). vLLM reuses whole 16-token blocks and reports 0. Negligible for
  performance; noted so the hit-rate columns are read correctly.
- **No cache flush in TRT-LLM.** vLLM has `POST /reset_prefix_cache` (needs
  `VLLM_SERVER_DEV_MODE=1`), SGLang `POST /flush_cache`, TRT-LLM none. The third cache control is
  therefore **prefix caching disabled** for every engine (`--no-enable-prefix-caching`,
  `--disable-radix-cache`, `kv_cache_config.enable_block_reuse: false`), alongside *cold* (fresh
  server per round) and *warm*.
- **TRT-LLM rejects prompts longer than `max_num_tokens` (8192) by default** because chunked
  prefill is off (HTTP 400 at agent turn 5, ≈8.35k tokens). vLLM and SGLang chunk prefill at 8192
  by default, so TRT-LLM runs with `--enable_chunked_prefill` — the only deviation from its
  defaults, chosen to give all three engines the same prefill scheduling semantics.
- **Default batch/token budgets differ** (max running requests and KV capacity differ). 1B compares engines at their defaults first; the
  tuned variants come afterwards and list every changed parameter.
