#!/bin/sh
# Pin the engine to the CPUs of the NUMA node local to its GPU, then exec it.
# LLMLAB_GPUS (e.g. "0" or "0,1") = container GPU indices the engine uses (also CUDA_VISIBLE_DEVICES).
# Lines starting with "[llmlab]" are collected into the run manifest.
set -e
cpus=""
use=${LLMLAB_GPUS:-0}
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader | sed 's/^/[llmlab] visible gpu: /'
  echo "[llmlab] engine uses gpu index: ${use}"
  first=${use%%,*}
  bus=$(nvidia-smi -i "$first" --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f' | tr -d ' ')
  dev=""
  for cand in "/sys/bus/pci/devices/${bus#0000}" "/sys/bus/pci/devices/$(echo "$bus" | cut -c5-)" "/sys/bus/pci/devices/$bus"; do
    [ -e "$cand" ] && dev="$cand" && break
  done
  if [ -n "$dev" ]; then
    node=$(cat "$dev/numa_node" 2>/dev/null || echo -1)
    [ "$node" -ge 0 ] 2>/dev/null && cpus=$(cat "/sys/devices/system/node/node${node}/cpulist")
  fi
  case "$use" in *,*) cpus="" ;; esac   # multi-GPU engines span NUMA nodes: do not pin
fi
if [ -n "$cpus" ] && command -v taskset >/dev/null 2>&1; then
  echo "[llmlab] cpu pinning: numa_node=${node} cpus=${cpus}"
  exec taskset -c "$cpus" "$@"
fi
echo "[llmlab] cpu pinning: none"
exec "$@"
