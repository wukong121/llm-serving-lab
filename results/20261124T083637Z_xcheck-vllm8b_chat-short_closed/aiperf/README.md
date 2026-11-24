AIPerf 0.14.0 cross-check of the same load point (Qwen3-8B, vLLM v0.34.0, GPU0, closed loop c=16,
256 requests, 256 in / 256 out, ignore_eos, thinking disabled). AIPerf `--isl 247` = user content
tokens; with the Qwen3 chat template this gives the same 256 prefill tokens as llmlab.

Command:
uvx aiperf profile --model Qwen/Qwen3-8B --url localhost:8000 --endpoint-type chat --streaming \
  --concurrency 16 --request-count 256 --warmup-request-count 16 --isl 247 --isl-stddev 0 \
  --osl 256 --osl-stddev 0 --extra-inputs ignore_eos:true \
  --extra-inputs '{"chat_template_kwargs":{"enable_thinking":false}}' --tokenizer Qwen/Qwen3-8B

| metric | llmlab | AIPerf | diff |
|---|---|---|---|
| output tok/s | 2315 | 2278 | +1.6% |
| TTFT mean / p95 ms | 113.6 / 146.8 | 113.8 / 154.1 | -0.2% / -4.7% |
| TPOT mean / p95 ms | 6.49 / 6.81 | 6.59 / 6.91 | -1.5% / -1.4% |
| E2E mean ms | 1769 | 1795 | -1.5% |

Runs were sequential (not simultaneous); all differences < 5%.
