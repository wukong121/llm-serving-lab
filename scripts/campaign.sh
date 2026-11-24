#!/usr/bin/env bash
# Run / resume a campaign detached from the terminal (survives SSH disconnects).
#   scripts/campaign.sh start  campaigns/<x>.yaml [--deadline 18:30]
#   scripts/campaign.sh stop   campaigns/<x>.yaml     # graceful: finish current unit, then stop
#   scripts/campaign.sh attach campaigns/<x>.yaml
#   scripts/campaign.sh status campaigns/<x>.yaml
# If the VM is stopped mid-run, just `start` again after boot: completed units are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
source env/env.sh
cmd=$1 file=$2; shift 2
name="llmlab-$(basename "$file" .yaml)"
mkdir -p logs
case "$cmd" in
  start)
    tmux has-session -t "$name" 2>/dev/null && { echo "$name already running"; exit 1; }
    log="logs/$(basename "$file" .yaml)_$(date -u +%Y%m%dT%H%M%SZ).log"
    # sg docker: the campaign launches containers; works before re-login adds the docker group
    tmux new-session -d -s "$name" \
      "sg docker -c 'HF_HUB_OFFLINE=1 uv run llmlab campaign run $file $*' 2>&1 | tee $log"
    echo "started tmux session $name, log: $log" ;;
  stop)   tmux send-keys -t "$name" C-c && echo "graceful stop requested ($name)" ;;
  attach) tmux attach -t "$name" ;;
  status) uv run llmlab campaign status "$file" ;;
  *) echo "unknown command $cmd" >&2; exit 2 ;;
esac
