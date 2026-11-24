#!/usr/bin/env bash
# Usage: serve/trtllm.sh <name> <gpu-index(es)> <port> <hf-model-id> [extra trtllm-serve args...]
# PyTorch backend of TensorRT-LLM via `trtllm-serve` (OpenAI-compatible). Telemetry disabled.
# Pass engine options as a YAML file with: --config /lab/serve/trtllm/<file>.yaml (repo mounted at /lab).
source "$(dirname "$0")/common.sh"
name=$1 gpus=$2 port=$3 model=$4; shift 4
image=${TRTLLM_IMAGE:-nvcr.io/nvidia/tensorrt-llm/release:1.3.0}
rev=$(model_revision "$model"); [[ -n "$rev" ]] || { echo "no pinned revision for $model" >&2; exit 1; }
cpuset=$(gpu_cpuset "${gpus%%,*}")
[[ "$gpus" == *,* ]] && cpuset=""

stop_container "$name"
docker run -d --name "$name" \
  --gpus "\"device=${gpus}\"" ${cpuset:+--cpuset-cpus "$cpuset"} \
  --ipc=host --shm-size 16g --ulimit memlock=-1 --ulimit stack=67108864 \
  -p "${port}:8000" \
  -v /data/cache/trtllm:/root/.cache \
  -v "${HF_HOME_HOST}:/root/.cache/huggingface" \
  -v "${LAB_ROOT}:/lab:ro" \
  -e HF_HUB_OFFLINE=1 ${DOCKER_ENV:-} \
  --label llmlab=1 \
  "$image" \
  trtllm-serve "$model" --revision "$rev" --served_model_name "$model" \
  --host 0.0.0.0 --port 8000 --no-telemetry \
  "$@"
wait_ready "$name" "$port"
