#!/usr/bin/env bash
# Usage: serve/vllm.sh <name> <gpu-index(es), e.g. 0 or 0,1> <port> <hf-model-id> [extra vllm serve args...]
# Image is pinned via VLLM_IMAGE (tag) — record the digest from the run manifest.
# DOCKER_ENV="-e K=V ..." adds container env vars (e.g. VLLM_SERVER_DEV_MODE=1 for /reset_prefix_cache).
source "$(dirname "$0")/common.sh"
name=$1 gpus=$2 port=$3 model=$4; shift 4
image=${VLLM_IMAGE:-vllm/vllm-openai:v0.34.0}
rev=$(model_revision "$model"); [[ -n "$rev" ]] || { echo "no pinned revision for $model" >&2; exit 1; }
cpuset=$(gpu_cpuset "${gpus%%,*}")
[[ "$gpus" == *,* ]] && cpuset=""   # multi-GPU: do not pin to one NUMA node

stop_container "$name"
docker run -d --name "$name" \
  --gpus "\"device=${gpus}\"" ${cpuset:+--cpuset-cpus "$cpuset"} \
  --ipc=host --shm-size 16g \
  -p "${port}:8000" \
  -v "${HF_HOME_HOST}:/root/.cache/huggingface" \
  -v /data/cache/vllm:/root/.cache/vllm \
  -e HF_HUB_OFFLINE=1 ${DOCKER_ENV:-} \
  --label llmlab=1 \
  "$image" \
  --model "$model" --revision "$rev" --served-model-name "$model" \
  --host 0.0.0.0 --port 8000 \
  "$@"
wait_ready "$name" "$port"
