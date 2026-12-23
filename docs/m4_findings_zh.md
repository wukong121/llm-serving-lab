# M4 结果：Kubernetes 上的推理服务与观测（阶段一 1E）

时间：2026-12-23。集群：`aks-osmo-flex-wus3`（AKS 1.36，控制面和系统节点池在 westus3），GPU 节点为 AKS flex node
（本机 2 × H100 NVL，Malaysia West，跨区域 VNet 对等互联，Pod 往返约 180 ms）。清单与配置都在 `k8s/`。

## 1. 交付内容

| 组件 | 位置 | 说明 |
|---|---|---|
| 推理服务 Helm chart | `k8s/charts/llm-serving` | M2/M3 选出的配置：vLLM v0.34.0（镜像按 digest 固定）+ Qwen3-32B-FP8 |
| Prometheus | `k8s/observe/prometheus-values.yaml` | `prometheus-community/prometheus` 31.3.1，系统节点池，5 s 抓取，保留 30 天，20 GiB 托管磁盘 |
| Grafana + 截图渲染 | `k8s/observe/grafana-values.yaml` | `grafana/grafana` 10.5.15（Grafana 12.3），数据源与看板自动配置，image renderer 生成截图 |
| 看板 | `k8s/observe/build_dashboard.py` → `dashboards/llm-serving.json` | "LLM serving + GPU"，16 个面板，由脚本生成，可复现 |
| GPU 指标 | `observe/k8s/`（M3） | GPU Operator 的 dcgm-exporter：1 s 采样，补充 SM 活跃度/占用率、NVLink 字节数 |

### 1.1 Helm chart 的设计

| 关注点 | 做法 | 原因 |
|---|---|---|
| 发布策略 | Deployment，`strategy: Recreate` | GPU 独占，滚动更新会因新 Pod 拿不到 GPU 而卡住 |
| 健康检查 | `startupProbe`（`/health`，最长 20 分钟）+ `readinessProbe` + `livenessProbe` | 冷启动要加载 32 GB 权重并捕获 CUDA graph；启动期间不能被 liveness 误杀，就绪前不接流量 |
| 资源 | requests = limits（38 CPU / 256 Gi / 1 GPU），Guaranteed QoS | 避免被驱逐和 CPU 限流带来的抖动 |
| 模型存储 | 只读本地 PV（hostPath + 节点亲和），可换成 `existingClaim` | 109 GB 模型留在数据盘，不占系统盘；多节点时应换成 Azure Files / Blob CSI 等共享卷 |
| 网络 | 普通 Pod 网络 + ClusterIP Service | 生产方式；压测时用的 hostNetwork 只是为了测量 |
| 可观测性 | Pod 注解 `prometheus.io/*`；默认打开 `--enable-mfu-metrics` | 自动被 Prometheus 发现；vLLM 自报带宽/算力利用率 |
| 版本 | 镜像 digest、模型 revision 写在 values 里 | 可复现，升级需要显式改动 |

### 1.2 观测栈的取舍

- **为什么不用 kube-prometheus-stack**：集群里 Azure ML 扩展已经运行了一套 Prometheus Operator（命名空间 `azureml`）。
  再装一套 operator 会争抢同一批 CRD 和对象，可能破坏 Azure ML 的监控。因此用**不带 operator 的独立 Prometheus**，
  通过 Kubernetes 服务发现只抓两类目标：GPU Operator 的 dcgm-exporter，以及 `llmlab` 命名空间里带注解的推理 Pod。
- **部署位置**：Prometheus 和 Grafana 都固定在系统节点池，不占 GPU 节点的 CPU，不干扰测量。
  跨区域抓取实测单次 360–540 ms，对 5 s 的抓取间隔没有影响。
- **生产环境建议**：对 ISV 客户，更推荐 **Azure Monitor 托管 Prometheus + Azure Managed Grafana**——免运维、长期存储、
  与 AKS 告警集成；本项目自建是为了不改动共享集群的 Azure 侧配置，且能离线复现。

## 2. 看板

![看板截图](figures/m4_grafana_dashboard.png)

截图为约 7 分钟的演示负载（先 16 个并发 agent 会话，再 chat-short 并发 8 → 32 → 96），chart 部署的 vLLM FP8，GPU0：

- **服务侧**：请求速率、token 吞吐（含"来自前缀缓存的 prompt token"）、运行中/排队中的请求、TTFT/ITL/E2E 的 P50/P95、
  KV 占用与前缀缓存命中率、**排队时间 vs prefill 时间**（用来区分"在排队"还是"在算"）。
- **GPU 侧**：DRAM/SM/Tensor 活跃度、功耗、SM 时钟、显存占用、PCIe/NVLink，以及 **vLLM 自报的 MBU/MFU**。
- 截图里能直接看到 M2/M3 的结论：agent 阶段前缀命中约 90%、prompt token 几乎全部来自缓存；并发到 96 时排队时间和 ITL 上升；
  功耗全程贴着 400 W，SM 时钟在 1.2–1.5 GHz 之间。

### 2.1 三种利用率口径的对照

同一段负载，比较 vLLM 自报的显存带宽利用率（MBU = 估算读取字节/s ÷ 3.9 TB/s）和 DCGM 的 DRAM 活跃度：

| 阶段 | 输出 tok/s | vLLM MBU | DCGM DRAM 活跃 | vLLM MFU | 功耗 |
|---|---:|---:|---:|---:|---:|
| agent，16 会话 | 587 | 62.6% | 44.5% | 9.9% | 397 W |
| chat-short c=8 | 529 | 57.7% | 58.6% | 4.0% | 397 W |
| chat-short c=32 | 1,508 | 44.7% | 45.3% | 11.1% | 395 W |
| chat-short c=96（窗口仅 11 s） | 3,706 | 43.4% | 30.5% | 14.4% | 397 W |

- 纯 decode 的 chat-short 上，两种口径非常接近（c=8：57.7% vs 58.6%；c=32：44.7% vs 45.3%），也与 M3 的屋顶线达成率
  （c=16 约 61%）一致——三个独立来源相互印证。
- agent 负载上 vLLM 的估算明显偏高（62.6% vs 44.5%）：推测它按完整上下文计算了 KV/prefill 的读取量，没有扣除前缀缓存命中的部分。
  **结论：vLLM 的 MBU/MFU 适合看趋势，前缀缓存场景下以 DCGM 为准。**

## 3. 部署方式对比

| 对比 | 吞吐 | TPOT P50 | TTFT P95 | 说明 |
|---|---:|---:|---:|---|
| 压测 Pod（hostNetwork，绑核）vs Docker（M1，8B，c=16） | +0.3% | −0.9% | −1.7% | 2026-12-21，同一镜像 digest |
| Helm chart（Pod 网络，不绑核）vs 压测 Pod（M3，32B FP8，c=16） | −0.0% | −0.2% | +2.9% | chart 的 Pod 被分到另一张 GPU |

- 从 Docker 到 K8s、从压测专用部署到生产风格的 chart，都**没有可测量的吞吐和 decode 损失**；chart 版 TTFT 高约 13 ms，
  在 2–3% 的同型号 GPU 卡间差异范围内（见 `env/hardware.md`），可能来自 Pod 网络多一跳和未绑核。

## 4. 限制

- **GPU 选择**：看板的 GPU 需要手动选择。dcgm-exporter 在这个 flex 节点上拿不到 Pod 与 GPU 的对应关系（`pod` 标签为空），
  chart 部署每次重建可能换到另一张卡（本次演示中就从 GPU1 换到了 GPU0）。可以用 nodeSelector/GPU 预留或给 exporter 开启
  pod-resources 解决。
- 单副本、单节点；没有配置告警、HPA 和多副本负载均衡（阶段二再涉及）。
- 本地 PV 把服务绑定在这一台节点上；多节点部署需要共享存储或模型预热方案。
- Prometheus 在 westus3、GPU 在 Malaysia West：跨区域抓取对 5 s 间隔没问题，但不适合 1 s 级别的抓取。
