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

## Change log

- **2026-12 (observed 12-21):** after the VM was deallocated during another PoC it landed on different
  physical GPUs: GPU0 `GPU-6a351a15-6a16-7d1b-1afb-96df43685aef`, GPU1
  `GPU-1aa97de3-35b7-81f3-5127-61833772ed1a` (November: `GPU-833e28f2…`, `GPU-493d736b…`). Same VBIOS
  96.00.9F.00.04, 400 W limit, NV12 topology and NUMA mapping. Every run manifest records the GPU UUID.
- The VM is now an AKS flex node; engines run as Pods (see `env/k8s.md`). Host Docker is masked by the
  flex-node agent.
- **2026-12-21 16:49 UTC → 12-22 01:38 UTC:** VM stopped (graceful, during M2) and came back on different
  physical GPUs: GPU0 `GPU-f0f250cc-cbc7-8658-52cb-2aaba834e289`, GPU1
  `GPU-ffc2cda7-4362-8346-6ecc-ef11eb6e7bf3`. M2 resumed automatically at 201/258 units. Units 1–201 ran
  on `GPU-6a351a15…`, the remaining 57 (trtllm gen-long c32/c64, trtllm agent-warm/cold, all nocache jobs)
  on `GPU-f0f250cc…`; no load point mixes hardware. A cross-hardware calibration is planned after M2.
- **2026-12-22/23 (during M3):** abrupt power-off (session status `crashed`); back on new GPUs: GPU0
  `GPU-4bd0de4c-5a1c-f160-2160-77fb6174b4ae`, GPU1 `GPU-f7a6f42a-6cb3-d51e-2405-43c190d1b69c`. M3 resumed at
  169/183. Units on `GPU-4bd0de4c…`: vllm-bf16 agent-warm (all) and gen-long c=64 rounds 1–2 (round 0 on
  `GPU-f0f250cc…`). That split point gives a free GPU-to-GPU comparison: same config, c=64, the new GPU is
  ≈2.3 % slower (1,347 → 1,317 tok/s; TPOT 37.4 → 38.4 ms) while round-to-round noise on one GPU is 0.1–0.3 %.
  1D Nsight profiles were taken on `GPU-4bd0de4c…`.
