# M2 结果：单卡推理引擎与 attention 后端对比（阶段一 1A + 1B）

测量时间：2026-12-21 07:58 – 12-22 05:30 UTC（中途 VM 停机约 9 小时，自动续跑）。
数据：`results/m2-engines-closed__*`（manifest、summary）；逐负载点统计 `analysis/m2/points.csv`；
图表与表格由 `analysis/m2_report.py` 从原始逐请求数据生成（原始数据归档在 `/data/llmlab-results`）。

## 1. 测量设置

| 项 | 设置 |
|---|---|
| 模型 | Qwen3-32B-FP8（revision `aa55da1e…`），关闭 thinking |
| 硬件 | 1 × H100 NVL 94 GB（引擎只用 GPU0，另一张卡由 Pod 占住保持空闲），CPU 绑在 GPU 所在 NUMA 节点 |
| 部署方式 | AKS flex 节点上的 Kubernetes Pod（hostNetwork、Guaranteed QoS），压测客户端在宿主机，见 `env/k8s.md` |
| 引擎 | vLLM v0.34.0（FlashAttention / FlashInfer）、SGLang v0.5.23（默认 fa3）、TensorRT-LLM 1.3.0（`trtllm-serve`），镜像按 digest 固定 |
| 引擎配置 | 各自默认值；唯一例外：TensorRT-LLM 打开 `--enable_chunked_prefill`（默认关闭时拒绝超过 8192 token 的 prompt，见 `env/preflight.md`） |
| 负载 | chat-short 256/256、rag-long 8k/256、gen-long 512/2k、agent-multiturn（约 6k 共享系统提示 + 6 轮，每轮 +300 in / 200 out） |
| 加压方式 | 闭环固定并发；每个点预热后 3 轮；输出长度用 `max_tokens` + `ignore_eos` 固定 |
| SLO（算 goodput） | TTFT ≤ 2 s（rag-long ≤ 5 s），TPOT ≤ 50 ms；goodput = 单个请求同时满足两项的请求速率 |

**数据质量**：86 个负载点、48,864 个测量请求（不含预热），**失败率全部为 0**；每个请求客户端计数的输入 token 与服务端一致，输出长度全部等于设定值。

**硬件说明**：测量中途 VM 停机后被分配到另一台物理机（GPU B，同型号同 VBIOS）。前 201 个单元在 GPU A，
其余 57 个单元在 GPU B：TensorRT-LLM 的 gen-long c=32/64、agent（warm/cold），以及三个引擎的 no-cache 组。
**没有任何负载点跨两张卡**。本轮没有做跨卡校准，因此下文中差异只有几个百分点、且涉及 GPU B 的对比都标了 †，
结论只作参考；差异在数倍量级的结论（如前缀缓存）不受影响。

## 2. 1A：vLLM attention 后端——FlashInfer 与 FlashAttention 基本无差别

| 负载 | 并发 | 输出吞吐 FA → FI | TTFT P95 变化 | TPOT P50 FA → FI (ms) |
|---|---:|---:|---:|---:|
| chat-short | 1 | 72 → 71（−2.1%） | −0.2% | 13.8 → 14.1 |
| chat-short | 16 | 972 → 958（−1.4%） | −0.8% | 14.8 → 15.0 |
| chat-short | 128 | 3,065 → 3,036（−1.0%） | −1.0% | 34.4 → 34.8 |
| rag-long | 1 | 55 → 53（−2.7%） | +1.5% | 14.5 → 15.0 |
| rag-long | 32 | 189 → 187（−1.3%） | +1.4% | 126.1 → 123.7 |

（完整 11 个点见 `analysis/m2/tables.md`。）

- 所有点上 FlashInfer 都在 FlashAttention 的 **±3% 以内**，吞吐普遍低 1–2.5%，decode 略慢约 2%。
- 在这个组合（vLLM v0.34、H100、FP8 权重、BF16 KV cache）下，attention 后端不是性能杠杆；vLLM 默认选的就是 FlashAttention，**不需要手动切换**。
- 原因推测：这个规模下 decode 的时间主要花在读权重（FP8 GEMM）上，attention 只占小头；两种后端的 attention kernel 差异被稀释。M3 的 Nsight 分析会验证这一点。

## 3. 1B：三个引擎对比（默认配置）

![吞吐](figures/m2_throughput.png)
![时延](figures/m2_latency.png)

### 3.1 单流（c=1）：vLLM decode 最快，TensorRT-LLM 首 token 慢约 10 ms

| 负载 | 指标 | vLLM | SGLang | TensorRT-LLM |
|---|---|---:|---:|---:|
| chat-short | TPOT P50 (ms) | **13.8** | 15.1 | 14.1 |
| chat-short | TTFT P50 (ms) | 38 | 38 | 48 |
| rag-long | TTFT P50 (ms) | **992** | 1,000 | 1,102 |
| gen-long | TPOT P50 (ms) | **13.9** | 15.2 | 14.2 |

- 单流 decode：vLLM 13.8 ms/token，比 SGLang 快约 9%，比 TensorRT-LLM 快约 2%。
- 粗略上限：FP8 权重约 34 GB（vLLM 实测加载 32.0 GiB），按 H100 NVL 显存带宽 3.9 TB/s，每步至少约 8.8 ms；实测 13.8 ms，相当于约 64% 的带宽利用。差距来自哪里（KV 读取、kernel 启动、调度空隙）留给 M3。
- TensorRT-LLM 在短 prompt 上 TTFT 固定多出约 10 ms，长 prompt（8k）上多出约 10%（1,102 vs 992 ms），说明它的 prefill 路径或前端有额外开销。

### 3.2 高并发：vLLM ≈ SGLang，TensorRT-LLM 低 7–14%

| 负载 | vLLM | SGLang | TensorRT-LLM |
|---|---:|---:|---:|
| chat-short，c=32 输出 tok/s | 1,474 | **1,504** | 1,295（−14%） |
| chat-short，c=128 输出 tok/s | 3,065 | **3,070** | 2,843（−7%） |
| gen-long，c=64 输出 tok/s | 2,224 | **2,225** | 2,065 †（−7%） |
| rag-long，c=32 输出 tok/s | **189** | 182 | 174（−8%） |

- vLLM 与 SGLang 在高并发吞吐上几乎打平（差异 < 2%）；TensorRT-LLM 默认配置下 TPOT 随并发上升更快（chat-short c=64：25.9 vs 22.1 ms），吞吐比每行最高值低 7–14%（表中百分比均相对该行最高值）。
- 这是**默认配置**的比较。TensorRT-LLM 的默认 batch/token 预算、CUDA graph 和 KV block 设置未针对本负载调优，计划中的"调优版"对比会单独做，结论可能改变。

### 3.3 prefill 重的负载：调度策略不同，取舍相反

rag-long（8k 输入）并发升高后 KV/prefill 成为瓶颈，三家吞吐都在约 180 tok/s 封顶，但**把压力转嫁到了不同的指标**：

| rag-long c=32 | vLLM | SGLang | TensorRT-LLM |
|---|---:|---:|---:|
| TTFT P95 | 19.7 s | **39.8 s** | 21.9 s |
| TPOT P50 | 126 ms | **75 ms** | 125 ms |

- SGLang 优先保住正在 decode 的请求（TPOT 低），新请求排队，TTFT 翻倍；vLLM 和 TensorRT-LLM 优先做 prefill，TTFT 低但已在生成的请求被拖慢（TPOT 远超 50 ms）。
- 对 ISV 的含义：同样的吞吐数字背后，用户体验完全不同——交互式 RAG（看重首字）和后台批量摘要（看重生成流畅度）应选不同的引擎或调度参数。这也是阶段二 PD 分离要解决的典型场景。

### 3.4 SLO 下的有效吞吐（goodput）

| 负载（SLO） | vLLM | SGLang | TensorRT-LLM |
|---|---:|---:|---:|
| chat-short（TTFT ≤ 2 s，TPOT ≤ 50 ms） | **9.40** req/s @ c=64 | **9.40** @ c=64 | 8.13 @ c=64 |
| rag-long（TTFT ≤ 5 s，TPOT ≤ 50 ms） | **0.58** @ c=8（94% 达标） | 0.46 @ c=4 | 0.43 @ c=4 |
| gen-long（TTFT ≤ 2 s，TPOT ≤ 50 ms） | 0.70 @ c=32 | **0.71** @ c=32 | 0.63 @ c=32 † |
| agent warm（TTFT ≤ 2 s，TPOT ≤ 50 ms） | **2.89** @ c=16 | 2.71 @ c=16 | 2.60 @ c=16 † |

- 按 goodput 排序，**vLLM 在四类负载中三类第一或并列第一**；SGLang 在 chat-short/gen-long 与 vLLM 持平；TensorRT-LLM 默认配置下低 10–26%。
- 并发档位是 1、4、8/16、32、64、128 的粗网格，真实峰值可能落在两档之间；下一步的开环（固定 QPS）测量会在拐点附近细扫。

## 4. Agentic 负载：前缀缓存是最大的杠杆

![前缀缓存](figures/m2_prefix_cache.png)

| 引擎 | 并发 | warm TTFT P95 (ms) | cold TTFT P95 (ms) | 关闭缓存 TTFT P95 (ms) | 吞吐 warm / 关闭 |
|---|---:|---:|---:|---:|---:|
| vLLM | 8 | 681 | **1,015** | 5,732 | 2.6× |
| SGLang | 8 | 628 | 2,504 | 7,762 | 2.5× |
| TensorRT-LLM | 8 | 675 † | 1,823 † | 6,313 † | 2.6× |
| vLLM | 32 | 2,437 | – | 16,300 | 4.2× |
| SGLang | 32 | 2,424 | – | 36,390 | 4.4× |

- 约 6k token 的共享系统提示 + 会话历史，命中率约 93%。打开前缀缓存后，**TTFT P95 降低 5–15 倍，吞吐提高 1.9–4.4 倍**，并发越高收益越大。三家在 warm 状态下差异很小。
- **冷启动差异明显**：服务刚启动、8 个会话同时开始时，vLLM 的 TTFT P95 只比 warm 高 50%，SGLang 和 TensorRT-LLM 高 2.7–4 倍。预检时已观察到原因：vLLM 让同时到达的请求复用正在计算的共享前缀，另外两家要等第一个请求算完才能命中。对 Agent 平台扩容（新副本上线、滚动发布后的冷启动）有直接影响。
- 关闭缓存时，SGLang 的 TTFT 随并发恶化最快（c=32：36 s vs vLLM 16 s），与 3.3 节的调度取舍一致。
- 对 ISV 的建议：Agent 类负载的容量规划必须按"有前缀缓存"的数字做，并且要保证会话路由到同一副本（会话亲和），否则会落到"关闭缓存"那一列。

## 5. 运行过程中的工程问题（已解决）

| 问题 | 处理 |
|---|---|
| 主机被另一个 PoC 用作 AKS flex 节点，Docker 被屏蔽 | 引擎改为 K8s Pod，部署方式对照（8B，c=16）与 Docker 差异在噪声内（吞吐 +0.3%，TPOT −0.9%） |
| device plugin 随机分配 GPU0/GPU1 | Pod 占住两张卡、引擎只用 GPU0 |
| TensorRT-LLM 写只读模型目录失败；默认不分块 prefill | `HF_MODULES_CACHE` 指到临时目录；打开 chunked prefill |
| VM 中途停机 9 小时、换了物理机 | 开机自启服务自动续跑（201 → 258），无数据损失、无重复 |

## 6. 限制

- 只比较了各引擎默认配置（TensorRT-LLM 打开了 chunked prefill）；调优后排序可能变化。
- 只有闭环测量；开环（Poisson 到达）的 goodput 与容量规划尚未做。
- 单模型（Qwen3-32B-FP8）、单卡、单机；结论不外推到其他模型规模、TP 或多节点。
- 部分对比跨两张同型号 GPU（†），未做跨卡校准。
- GPU 侧指标来自集群共享的 dcgm-exporter（30 s 粒度，缺 SM 活跃度和 NVLink），本轮未用于结论。

## 7. 下一步

1. 开环 QPS 扫描：在各引擎拐点附近（chat-short 约 6–12 req/s，agent 约 2–4 req/s，rag-long 约 0.4–0.7 req/s）细扫 goodput，作为容量规划输入。
2. 调优版对比：TensorRT-LLM（batch/token 预算、CUDA graph）与 SGLang/vLLM 的调度参数，列出每个改动。
3. M3：精度（BF16 / FP8 / FP8 KV）与瓶颈分析（理论带宽上限 vs 实测、Nsight timeline），需要和 PoC 方商量临时提高 dcgm-exporter 的采样频率和指标。
