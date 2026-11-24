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

- HF cache on `/data` and model download (with revision hashes)
- DCGM / dcgm-exporter
- k3s + GPU Operator (before 1E)
