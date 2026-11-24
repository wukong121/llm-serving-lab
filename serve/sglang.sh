#!/usr/bin/env bash
# Usage: serve/sglang.sh <name> <gpu-index(es)> <port> <hf-model-id> [extra sglang launch_server args...]
# Prefix-cache reset endpoint: POST /flush_cache. `--enable-cache-report` returns cached_tokens in usage.
source "$(dirname "$0")/common.sh"
name=$1 gpus=$2 port=$3 model=$4; shift 4
image=${SGLANG_IMAGE:-lmsysorg/sglang:v0.5.23}
rev=$(model_revision "$model"); [[ -n "$rev" ]] || { echo "no pinned revision for $model" >&2; exit 1; }
cpuset=$(gpu_cpuset "${gpus%%,*}")
[[ "$gpus" == *,* ]] && cpuset=""

stop_container "$name"
docker run -d --name "$name" \
  --gpus "\"device=${gpus}\"" ${cpuset:+--cpuset-cpus "$cpuset"} \
  --ipc=host --shm-size 16g \
  -p "${port}:8000" \
  -v /data/cache/sglang:/root/.cache \
  -v "${HF_HOME_HOST}:/root/.cache/huggingface" \
  -e HF_HUB_OFFLINE=1 ${DOCKER_ENV:-} \
  --label llmlab=1 \
  "$image" \
  python3 -m sglang.launch_server \
  --model-path "$model" --revision "$rev" --served-model-name "$model" \
  --host 0.0.0.0 --port 8000 --enable-cache-report --enable-metrics \
  "$@"
wait_ready "$name" "$port"
