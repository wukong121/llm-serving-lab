#!/usr/bin/env bash
# Usage: serve/k8s.sh <engine: vllm|sglang|trtllm> <pod-name> <port> <gpus> <hf-model-id> [engine args...]
# Creates the engine Pod on the flex GPU node and blocks until it serves on localhost:<port>.
# Engine config files from serve/k8s/files/ are mounted at /llmlab/ (e.g. --config /llmlab/trtllm-no-block-reuse.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
source env/env.sh
exec uv run --quiet python -m llmlab.k8s_cli up "$@"
