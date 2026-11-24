#!/usr/bin/env bash
# Download models into $HF_HOME and record the resolved commit hash in env/models.lock.tsv.
set -euo pipefail
source "$(dirname "$0")/env.sh"
lock="$(dirname "$0")/models.lock.tsv"
models=("${@:-Qwen/Qwen3-8B Qwen/Qwen3-32B-FP8 Qwen/Qwen3-32B}")
for m in ${models[@]}; do
  echo ">>> $m"
  path=$(uvx --from huggingface_hub hf download "$m" --exclude "*.pth" --exclude "original/*" | tail -1 | sed "s/^path=//")
  rev=$(basename "$path")
  size=$(du -shL "$path" | cut -f1)
  grep -v "^$m	" "$lock" 2>/dev/null > "$lock.tmp" || true
  printf '%s\t%s\t%s\t%s\n' "$m" "$rev" "$size" "$(date -u +%FT%TZ)" >> "$lock.tmp"
  sort "$lock.tmp" > "$lock" && rm "$lock.tmp"
done
cat "$lock"
