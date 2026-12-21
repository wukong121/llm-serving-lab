# Environment setup log

Commands actually executed on the VM, in order.

## 1. NVIDIA driver (2026-11-24)

```bash
wget https://us.download.nvidia.com/tesla/620.70.10/nvidia-driver-local-repo-ubuntu2404-620.70.10_1.0-1_amd64.deb
sudo dpkg -i nvidia-driver-local-repo-ubuntu2404-620.70.10_1.0-1_amd64.deb
sudo cp /var/nvidia-driver-local-repo-ubuntu2404-620.70.10/nvidia-driver-*-keyring.gpg /usr/share/keyrings/
sudo apt update
sudo apt install -y nvidia-open
```

Problem: DKMS built the module, but `modprobe nvidia` failed with `Key was rejected by service`
because the VM uses Trusted Launch with Secure Boot on, and the DKMS signing key is not enrolled in MOK.

Fix (run from outside the VM):

```bash
az vm deallocate -g <rg> -n <vm>
az vm update     -g <rg> -n <vm> --enable-secure-boot false
az vm start      -g <rg> -n <vm>
```

Verified: `mokutil --sb-state` → disabled; `nvidia-smi` shows 2 × H100 NVL; `topo -m` shows `NV12`.

## 2. Docker Engine + NVIDIA Container Toolkit

```bash
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu noble stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin nvidia-container-toolkit

sudo mkdir -p /data/docker
sudo systemctl stop docker docker.socket
echo '{"data-root": "/data/docker"}' | sudo tee /etc/docker/daemon.json
sudo nvidia-ctk runtime configure --runtime=docker   # merges the nvidia runtime into daemon.json
sudo systemctl start docker
sudo usermod -aG docker $USER                        # takes effect on next login
```

Versions: Docker 29.10.0, NVIDIA Container Toolkit 1.20.2.

Verified: `docker info` → DockerRootDir `/data/docker`;
`docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L` lists both GPUs.

## Pending



- k3s + GPU Operator (before 1E)

## 3. Python tooling (uv)

uv installed from the GitHub release tarball (sha256 verified) into `~/.local/bin` (uv 0.13.9).
`source env/env.sh` sets PATH and `HF_HOME=/data/hf`. `uv sync` installs the `llmlab` package.

The current shell user was added to the `docker` group; until re-login, run docker commands
via `sg docker -c '...'`.

## 4. Models

`env/download_models.sh` downloads into `/data/hf` and pins the resolved commit in
`env/models.lock.tsv`. `serve/*.sh` reads the revision from that file and starts containers with
`HF_HUB_OFFLINE=1`.

## 5. Observability

`cd observe && docker compose up -d` → dcgm-exporter 4.9.0 (:9400, 1 s, DCP profiling fields incl.
SM active/occupancy, tensor, DRAM, NVLink), Prometheus v3.16.0 (:9090, 1 s scrape, data in
/data/prometheus), Grafana 13.3.1 (:3000, data in /data/grafana).

## 6. Engine images

> Correction (2026-12-21): Docker 29 uses the containerd image store, so images were in
> `/var/lib/containerd` on the OS disk, **not** in `/data/docker` as assumed. That store now sits in
> `/data/containerd-host`. Engines now run on Kubernetes (`env/k8s.md`) by the same digests.

| Engine | Image | Digest |
|---|---|---|
| vLLM | vllm/vllm-openai:v0.34.0 | sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1 |
| SGLang | lmsysorg/sglang:v0.5.23 | sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f |
| TensorRT-LLM | nvcr.io/nvidia/tensorrt-llm/release:1.3.0 | sha256:bb9a0c29b6b5f52e142c324eb2f4e2f114fc7573dc1c6d4d1495e4ebc6afdfbf |

Compile/JIT caches persist under `/data/cache/{vllm,sglang,trtllm}` (cuts vLLM restart 235 s → 65 s).
Preflight results: `env/preflight.md`.
