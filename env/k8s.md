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
| Resources | Guaranteed QoS; by default the Pod **reserves both GPUs** (76 CPU / 512 Gi / 2 GPU) and the engine uses only GPU0 via `CUDA_VISIBLE_DEVICES` (`CUDA_DEVICE_ORDER=PCI_BUS_ID`) | the device plugin otherwise picks either card (seen in the preflight), so engines would be compared on different physical GPUs; reserving the node also enforces the plan's "other GPU idle" rule. Stage-2 replicas (C1) set `reserve_gpus=1` |
| CPU/NUMA | `entry.sh` reads the assigned GPU's NUMA node and `taskset`s the engine to its CPUs | kubelet runs without a CPU manager policy; this reproduces the docker `--cpuset-cpus` pinning |
| GPU choice | always GPU0 (bus 00000001, NUMA 0) for single-GPU runs; visible GPUs, used index and pinning are logged and copied into each run manifest | reproducible placement |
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

## Preflight on Kubernetes (2026-12-21)

All 20 benchmark/config combinations of `campaigns/m2-engines-closed.yaml` ran in a reduced form
(1 round, c=2) as Pods: every request succeeded, client token counts matched the server, output
lengths were exact, and the warm / cold / nocache controls behaved as designed. Startup with warm
compile caches: vLLM ≈ 70 s, SGLang ≈ 200 s, TRT-LLM ≈ 75 s (the first vLLM 32B start in a Pod took
716 s while caches were rebuilt).

Issues found and fixed:
- TRT-LLM writes `$HF_HOME/modules/hf_remote_code.lock`; with models mounted read-only it failed
  (`Read-only file system`). `HF_MODULES_CACHE=/tmp/hf_modules` fixes it; models stay read-only.
- The device plugin assigned GPU0 or GPU1 at random → now the whole node is reserved and the engine
  is restricted to GPU0 (see table above).
- A Pod whose launch failed was not deleted by the campaign; now cleaned up.

Disk: after pulling all three engine images the OS disk has ≈95 GB free (kubelet image GC starts at
85 % usage ≈ 210 GB used).
