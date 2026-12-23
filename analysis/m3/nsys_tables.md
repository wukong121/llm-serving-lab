#### vllm-fp8_chat_c1

capture 6.9 s; GPU busy (union of kernels) **99.0%** of the capture; 512 forward passes, 13.46 ms per pass (13.39 ms of kernels)

FP8 GEMM achieved weight bandwidth (share of 3.9 TB/s): MLP gate+up 83%, MLP down 74%, QKV proj 73%, O proj 63%

| kernel category | share of kernel time | calls |
|---|---:|---:|
| GEMM (FP8 DeepGEMM) | 77.7% | 131,072 |
| attention | 7.1% | 66,048 |
| norm / RoPE / activation (fused Triton) | 6.7% | 164,352 |
| FP8 activation quantisation | 3.7% | 131,072 |
| GEMM (lm_head BF16 / cuBLAS) | 3.3% | 512 |
| KV cache write | 1.2% | 32,768 |
| other | 0.2% | 6,674 |
| sampling / logits | 0.1% | 1,536 |

#### vllm-fp8_chat_c64

capture 6.5 s; GPU busy (union of kernels) **99.2%** of the capture; 259 forward passes, 25.05 ms per pass (25.03 ms of kernels)

FP8 GEMM achieved weight bandwidth (share of 3.9 TB/s): MLP gate+up 49%, MLP down 46%, QKV proj 46%, O proj 40%

| kernel category | share of kernel time | calls |
|---|---:|---:|
| GEMM (FP8 DeepGEMM) | 68.2% | 66,304 |
| attention | 15.4% | 33,219 |
| norm / RoPE / activation (fused Triton) | 6.9% | 83,139 |
| FP8 activation quantisation | 6.4% | 66,304 |
| GEMM (lm_head BF16 / cuBLAS) | 1.9% | 259 |
| KV cache write | 1.0% | 16,576 |
| other | 0.2% | 4,106 |
| sampling / logits | 0.1% | 777 |

#### vllm-fp8_rag_c1

capture 9.0 s; GPU busy (union of kernels) **98.9%** of the capture; 512 forward passes, 17.62 ms per pass (17.49 ms of kernels)

FP8 GEMM achieved weight bandwidth (share of 3.9 TB/s): MLP gate+up 67%, MLP down 61%, QKV proj 60%, O proj 53%

| kernel category | share of kernel time | calls |
|---|---:|---:|
| GEMM (FP8 DeepGEMM) | 72.2% | 131,072 |
| attention | 13.1% | 65,920 |
| norm / RoPE / activation (fused Triton) | 6.7% | 164,352 |
| FP8 activation quantisation | 4.2% | 131,072 |
| GEMM (lm_head BF16 / cuBLAS) | 2.5% | 512 |
| KV cache write | 1.1% | 32,768 |
| other | 0.2% | 6,802 |
| sampling / logits | 0.1% | 1,536 |

