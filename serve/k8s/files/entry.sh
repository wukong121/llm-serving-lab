#!/bin/sh
# Pin the engine to the CPUs of the NUMA node local to the first assigned GPU, then exec it.
# Lines starting with "[llmlab]" are collected into the run manifest.
set -e
cpus=""
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader | sed 's/^/[llmlab] gpu: /'
  bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1 | tr 'A-F' 'a-f' | tr -d ' ')
  dev=""
  for cand in "/sys/bus/pci/devices/${bus#0000}" "/sys/bus/pci/devices/$(echo "$bus" | cut -c5-)" "/sys/bus/pci/devices/$bus"; do
    [ -e "$cand" ] && dev="$cand" && break
  done
  if [ -n "$dev" ]; then
    node=$(cat "$dev/numa_node" 2>/dev/null || echo -1)
    [ "$node" -ge 0 ] 2>/dev/null && cpus=$(cat "/sys/devices/system/node/node${node}/cpulist")
  fi
  # multi-GPU pods span NUMA nodes: do not pin
  [ "$(nvidia-smi -L | wc -l)" -gt 1 ] && cpus=""
fi
if [ -n "$cpus" ] && command -v taskset >/dev/null 2>&1; then
  echo "[llmlab] cpu pinning: numa_node=${node} cpus=${cpus}"
  exec taskset -c "$cpus" "$@"
fi
echo "[llmlab] cpu pinning: none"
exec "$@"
