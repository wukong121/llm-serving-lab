# Hardware baseline

Recorded 2026-11-24 (after Secure Boot was disabled and the VM restarted).

| Item | Value |
|---|---|
| VM SKU / region | Standard_NC80adis_H100_v5 / Malaysia West (Trusted Launch, Secure Boot **disabled**, vTPM on) |
| CPU | AMD EPYC 9V84, 80 vCPU, 1 socket, 2 NUMA nodes (node0: 0-39, node1: 40-79) |
| Memory | 629 GiB, no swap |
| OS / kernel | Ubuntu 24.04.5 LTS / 7.0.0-1020-azure |
| GPU | 2 × NVIDIA H100 NVL, 95830 MiB each, VBIOS 96.00.9F.00.04 |
| GPU power limit / max clocks | 400 W / SM 1785 MHz, MEM 2619 MHz (default, not locked) |
| Driver / CUDA (UMD) | 620.70.10 (nvidia-open, DKMS) / 13.5 |
| Persistence mode | On (`nvidia-persistenced` service) |
| GPU interconnect | GPU0 ↔ GPU1 `NV12` — 12 active NVLinks × 26.562 GB/s ≈ 318.75 GB/s per direction |
| GPU ↔ NUMA | GPU0 (bus 00000001:00:00.0) → NUMA 0, CPU 0-39; GPU1 (00000002:00:00.0) → NUMA 1, CPU 40-79 |

## Storage

| Mount | Size | Type | Use |
|---|---|---|---|
| `/` | 256 GB | OS disk | OS only |
| `/data` | 1 TB | Persistent data disk, mounted by UUID | docker data-root, HF cache, engines, results |
| `/mnt` | 256 GB | Azure temp (resource) disk | **Ephemeral** |
| `nvme0n1`, `nvme1n1` | 2 × 3.5 TB | Local NVMe, unformatted | **Ephemeral** — wiped on deallocate |

Note: `/dev/sdX` names change across reboots (data disk was `sda` before reboot, `sdc` after). Never hard-code device names.

Raw dumps: `nvidia-smi -q`, `nvidia-smi topo -m`, `nvidia-smi nvlink -s` can be regenerated with `env/collect_baseline.sh`.
