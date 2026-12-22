### 1A vLLM attention backend: FlashInfer relative to FlashAttention

| workload | conc | out tok/s FA | out tok/s FI | Δ | TTFT P95 Δ | TPOT P50 FA → FI (ms) |
|---|---:|---:|---:|---:|---:|---:|
| chat-short | 1 | 72 | 71 | -2.1% | -0.2% | 13.8 → 14.1 |
| chat-short | 4 | 275 | 273 | -0.7% | +1.7% | 14.1 → 14.2 |
| chat-short | 16 | 972 | 958 | -1.4% | -0.8% | 14.8 → 15.0 |
| chat-short | 32 | 1,474 | 1,437 | -2.5% | -0.3% | 18.5 → 19.0 |
| chat-short | 64 | 2,406 | 2,347 | -2.5% | +0.4% | 22.1 → 22.8 |
| chat-short | 128 | 3,065 | 3,036 | -1.0% | -1.0% | 34.4 → 34.8 |
| rag-long | 1 | 55 | 53 | -2.7% | +1.5% | 14.5 → 15.0 |
| rag-long | 4 | 125 | 123 | -1.4% | +1.6% | 20.6 → 20.9 |
| rag-long | 8 | 158 | 157 | -0.8% | +1.7% | 35.3 → 35.5 |
| rag-long | 16 | 182 | 181 | -0.5% | +1.9% | 69.0 → 69.1 |
| rag-long | 32 | 189 | 187 | -1.3% | +1.4% | 126.1 → 123.7 |

### 1B Peak goodput (requests/s meeting TTFT and TPOT SLO) and the concurrency where it occurs

| workload (SLO) | vLLM | SGLang | TensorRT-LLM |
|---|---:|---:|---:|
| chat-short (TTFT ≤ 2 s, TPOT ≤ 50 ms) | 9.40 @ c=64 (100% in SLO) | 9.40 @ c=64 (100% in SLO) | 8.13 @ c=64 (98% in SLO) |
| rag-long (TTFT ≤ 5 s, TPOT ≤ 50 ms) | 0.58 @ c=8 (94% in SLO) | 0.46 @ c=4 (100% in SLO) | 0.43 @ c=4 (100% in SLO) |
| gen-long (TTFT ≤ 2 s, TPOT ≤ 50 ms) | 0.70 @ c=32 (100% in SLO) | 0.71 @ c=32 (100% in SLO) | 0.63 @ c=32 (100% in SLO) † |
| agent-warm (TTFT ≤ 2 s, TPOT ≤ 50 ms) | 2.89 @ c=16 (100% in SLO) | 2.71 @ c=16 (100% in SLO) | 2.60 @ c=16 (100% in SLO) † |

† measured on GPU B (VM moved to other hardware mid-campaign).

### 1B Single stream (c=1) and highest concurrency

| workload | metric | vLLM | SGLang | TensorRT-LLM |
|---|---|---:|---:|---:|
| chat-short | TPOT P50 @ c=1 (ms) | 13.8 | 15.1 | 14.1 |
| chat-short | TTFT P50 @ c=1 (ms) | 38 | 38 | 48 |
| chat-short | out tok/s @ c=128 | 3,065 | 3,070 | 2,843 |
| rag-long | TPOT P50 @ c=1 (ms) | 14.5 | 15.9 | 15.2 |
| rag-long | TTFT P50 @ c=1 (ms) | 992 | 1,000 | 1,102 |
| rag-long | out tok/s @ c=32 | 189 | 182 | 174 |
| gen-long | TPOT P50 @ c=1 (ms) | 13.9 | 15.2 | 14.2 |
| gen-long | TTFT P50 @ c=1 (ms) | 61 | 61 | 75 |
| gen-long | out tok/s @ c=64 | 2,224 | 2,225 | 2,065 † |

### Prefix cache states, agent-multiturn

| engine | conc | warm TTFT P95 | cold TTFT P95 | no-cache TTFT P95 | warm / no-cache out tok/s |
|---|---:|---:|---:|---:|---:|
| vLLM | 4 | 377 | – | 3,910 | 1.9× |
| vLLM | 8 | 681 | 1,015 | 5,732 | 2.6× |
| vLLM | 16 | 1,300 | – | 6,828 | 3.4× |
| vLLM | 32 | 2,437 | – | 16,300 | 4.2× |
| SGLang | 4 | 342 | – | 3,951 | 1.9× |
| SGLang | 8 | 628 | 2,504 | 7,762 | 2.5× |
| SGLang | 16 | 1,275 | – | 15,007 | 3.3× |
| SGLang | 32 | 2,424 | – | 36,390 | 4.4× |
| TensorRT-LLM | 4 | 471 | – | 4,309 | 1.9× |
| TensorRT-LLM | 8 | 675 | 1,823 | 6,313 | 2.6× |
| TensorRT-LLM | 16 | 1,336 | – | 6,790 | 3.4× |
| TensorRT-LLM | 32 | 2,596 | – | 19,187 | 4.1× |
