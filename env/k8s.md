# Running the engines on Kubernetes (AKS flex GPU node)

Since 2026-12 the VM is also an **AKS flex node** (`aks-osmo-flex-wus3`, pool `flexgpu`) used by
another PoC. The flex-node agent runs a Kubernetes worker in a systemd-nspawn container (`kube1`)
and masks host Docker. Benchmarks therefore run the engines as **Pods**; the campaign runner and
the load-generating client stay on the host.

## Design

| Concern | Choice | Why |
|---|---|---|
| Network path | Pod `hostNetwork: true`, client on the host → `localhost:8000` | kube1 shares the host network namespace; same path as the earlier docker runs, no CNI hop, no cross-region latency (AKS control plane is in westus3, ≈180 ms away) |
| Placement | `nodeSelector` = this node, toleration for `llmlab.io/benchmark` | the window script taints the node so no other GPU job lands during measurement |
| Resources | Guaranteed QoS: 38 CPU / 256 Gi / 1 GPU per GPU requested | avoids eviction and burst throttling differences between runs |
| CPU/NUMA | `entry.sh` reads the assigned GPU's NUMA node and `taskset`s the engine to its CPUs | kubelet runs without a CPU manager policy; this reproduces the docker `--cpuset-cpus` pinning |
| GPU choice | device plugin picks; the GPU UUID and pinning are logged and copied into each run manifest | not controllable without a CPU/topology manager; recorded instead |
| Models | host `/data/hf` bound **read-only** into kube1 (`machinectl bind`), `hostPath` in the Pod | 109 GB stays on the data disk; the bind is runtime-only and re-applied by `k8s-window.sh start` |
| Compile caches | `hostPath` under kube1's own filesystem `/var/lib/llmlab-cache/<engine>` | small; keeps vLLM restarts at ~1 min |
| Images | referenced **by digest** (the ones validated in `env/preflight.md`), pre-pulled with `k8s-window.sh prepull` | identical bits to the earlier docker preflight; images live on the OS disk (kubelet image GC at 85 %) |
| GPU metrics | GPU Operator's `nvidia-dcgm-exporter` (shared, 30 s, no SM-active / NVLink bytes) | not modified; richer 1 s profiling for M3 needs an agreed temporary change |
| Exclusivity | before every unit the campaign checks for foreign GPU Pods on the node and waits | protects measurements if the taint is missing or a job was already running |

## Workflow

```bash
export KUBECONFIG=~/.kube/osmo-flex-admin          # admin kubeconfig (not in git)
scripts/k8s-window.sh start                         # bind models, seed caches, taint node
scripts/k8s-window.sh prepull vllm sglang trtllm    # once per image set (~106 GB)
scripts/campaign.sh start campaigns/m2-engines-closed.yaml --deadline 18:30
scripts/k8s-window.sh end                           # remove taint when the window is over
```

The host must not run Docker (the flex node masks it). Nothing in these scripts stops or
reconfigures kube1, containerd or the cluster add-ons.
