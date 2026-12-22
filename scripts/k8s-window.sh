#!/usr/bin/env bash
# Benchmark window on the shared AKS flex GPU node (see env/k8s.md).
#   scripts/k8s-window.sh start            # bind models into kube1, taint node, check GPUs are free
#   scripts/k8s-window.sh end              # remove the taint (node is available to other jobs again)
#   scripts/k8s-window.sh status
#   scripts/k8s-window.sh prepull [vllm sglang trtllm]   # pull engine images onto the node
# Never stops or modifies kube1 itself; the read-only bind of /data/hf lasts until kube1 restarts.
set -euo pipefail
cd "$(dirname "$0")/.."
source env/env.sh
export KUBECONFIG=${KUBECONFIG:-$HOME/.kube/osmo-flex-admin}
NODE=${LLMLAB_NODE:-dev-h100-dual-yixing}
TAINT="llmlab.io/benchmark=true:NoSchedule"
K1=/var/lib/machines/kube1

leader() { machinectl show kube1 -p Leader --value; }
bound() { sudo grep -q " $1 " "/proc/$(leader)/mounts"; }
hf_bound() { bound /data/hf; }

case "${1:-status}" in
  start)
    if systemctl is-active -q docker; then
      echo "WARNING: host docker is running; the flex node expects it masked (see env/k8s.md)" >&2
    fi
    if ! hf_bound; then
      sudo machinectl bind --read-only --mkdir kube1 /data/hf /data/hf
      echo "bound /data/hf read-only into kube1"
    fi
    # profiling (M3/1D): Nsight Systems CLI (read-only) and the report directory
    sudo mkdir -p /data/tools /data/llmlab-profiles && sudo chown "$USER:$USER" /data/llmlab-profiles
    bound /data/tools || sudo machinectl bind --read-only --mkdir kube1 /data/tools /data/tools
    bound /data/llmlab-profiles || sudo machinectl bind --mkdir kube1 /data/llmlab-profiles /data/llmlab-profiles
    for e in vllm sglang trtllm; do   # one-time seed of compile caches into kube1's filesystem
      if [ -d "/data/cache/$e" ] && ! sudo test -d "$K1/var/lib/llmlab-cache/$e"; then
        sudo mkdir -p "$K1/var/lib/llmlab-cache" && sudo cp -a "/data/cache/$e" "$K1/var/lib/llmlab-cache/$e"
        echo "seeded $e compile cache"
      fi
    done
    kubectl apply -f - >/dev/null <<YAML
apiVersion: v1
kind: Namespace
metadata: {name: llmlab}
YAML
    kubectl taint node "$NODE" "$TAINT" --overwrite >/dev/null
    echo "node $NODE tainted ($TAINT)"
    echo "foreign GPU pods on node: $(uv run --quiet python -m llmlab.k8s_cli foreign)"
    ;;
  end)
    kubectl taint node "$NODE" "${TAINT%%=*}:NoSchedule-" >/dev/null 2>&1 || true
    echo "taint removed; llmlab pods still running: $(kubectl -n llmlab get pods --no-headers 2>/dev/null | wc -l)"
    ;;
  status)
    kubectl get node "$NODE" -o jsonpath='{.spec.taints}{"\n"}'
    echo "foreign GPU pods: $(uv run --quiet python -m llmlab.k8s_cli foreign)"
    kubectl -n llmlab get pods -o wide 2>/dev/null || true
    hf_bound && echo "/data/hf bound into kube1 (ro): $(sudo grep " /data/hf " /proc/$(leader)/mounts | cut -d" " -f4 | cut -d, -f1)" || echo "/data/hf not bound into kube1"
    ;;
  prepull)
    shift; engines=${*:-vllm sglang trtllm}
    for e in $engines; do
      img=$(uv run --quiet python -c "from llmlab.k8s import IMAGES; print(IMAGES['$e'])")
      kubectl -n llmlab delete pod "prepull-$e" --ignore-not-found >/dev/null
      kubectl apply -f - >/dev/null <<YAML
apiVersion: v1
kind: Pod
metadata: {name: prepull-$e, namespace: llmlab}
spec:
  restartPolicy: Never
  nodeSelector: {kubernetes.io/hostname: $NODE}
  tolerations: [{key: llmlab.io/benchmark, operator: Exists, effect: NoSchedule}]
  containers: [{name: pull, image: "$img", command: ["true"], resources: {requests: {cpu: 100m, memory: 64Mi}}}]
YAML
      echo "pulling $e ($img)..."
    done
    for e in $engines; do
      kubectl -n llmlab wait pod "prepull-$e" --for=jsonpath='{.status.phase}'=Succeeded --timeout=3h
      kubectl -n llmlab delete pod "prepull-$e" >/dev/null
    done
    df -h / | tail -1
    ;;
  *) echo "usage: $0 start|end|status|prepull [engines]" >&2; exit 2 ;;
esac
