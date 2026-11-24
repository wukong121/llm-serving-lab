#!/usr/bin/env bash
# Dump hardware/software baseline into env/baseline/<timestamp>/ for later reference.
set -euo pipefail
out="$(dirname "$0")/baseline/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
nvidia-smi -q            > "$out/nvidia-smi-q.txt"
nvidia-smi topo -m       > "$out/topo.txt"
nvidia-smi nvlink -s     > "$out/nvlink.txt"
lscpu                    > "$out/lscpu.txt"
free -h                  > "$out/free.txt"
lsblk -o NAME,SIZE,TYPE,MOUNTPOINT > "$out/lsblk.txt"
uname -a                 > "$out/uname.txt"
docker version           > "$out/docker.txt" 2>&1 || true
curl -s -H Metadata:true --max-time 3 \
  "http://169.254.169.254/metadata/instance/compute/vmSize?api-version=2021-02-01&format=text" > "$out/vm_size.txt" || true
echo "$out"
