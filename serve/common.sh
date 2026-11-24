# Shared helpers for serve/*.sh
set -euo pipefail
LAB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HF_HOME_HOST="${HF_HOME:-/data/hf}"

# CPU set of the NUMA node local to a GPU index (GPU0 → node0, GPU1 → node1 on this VM).
gpu_cpuset() {
  local bus node
  bus=$(nvidia-smi -i "$1" --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f')
  node=$(cat "/sys/bus/pci/devices/${bus#0000}/numa_node" 2>/dev/null || echo -1)
  [[ -e "/sys/bus/pci/devices/${bus#0000}" ]] || node=$(cat "/sys/bus/pci/devices/${bus:4}/numa_node" 2>/dev/null || echo -1)
  if [[ "$node" -ge 0 ]]; then cat "/sys/devices/system/node/node${node}/cpulist"; fi
}

# Pinned revision of a model from env/models.lock.tsv
model_revision() {
  awk -F'\t' -v m="$1" '$1==m {print $2}' "$LAB_ROOT/env/models.lock.tsv"
}

# Block until the OpenAI endpoint answers, or the container dies.
wait_ready() {
  local name=$1 port=$2 timeout=${3:-1200} t=0
  until curl -sf "http://localhost:${port}/v1/models" >/dev/null; do
    if ! docker ps --format '{{.Names}}' | grep -qx "$name"; then
      echo "container $name exited:" >&2; docker logs --tail 50 "$name" >&2; return 1
    fi
    sleep 5; t=$((t+5))
    if (( t >= timeout )); then echo "timeout waiting for $name" >&2; return 1; fi
  done
  echo "$name ready on :$port after ${t}s"
}

# Stop only the container this lab started, by name.
stop_container() { docker rm -f "$1" >/dev/null 2>&1 || true; }
