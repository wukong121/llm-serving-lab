#!/usr/bin/env bash
# Manage the reboot-safe campaign service.
#   scripts/campaign-service.sh start  <name>   # install + enable + start (survives reboots)
#   scripts/campaign-service.sh stop   <name>   # stop now, disable auto-start, remove node taint
#   scripts/campaign-service.sh status <name>
#   scripts/campaign-service.sh logs   <name>
set -euo pipefail
cd "$(dirname "$0")/.."
cmd=$1 name=$2 unit="llmlab-campaign@$2.service"
[ -f "campaigns/$name.yaml" ] || { echo "no campaigns/$name.yaml" >&2; exit 2; }
case "$cmd" in
  start)
    sudo install -m 0644 scripts/llmlab-campaign@.service /etc/systemd/system/llmlab-campaign@.service
    sudo systemctl daemon-reload
    sudo systemctl enable --now "$unit"
    echo "started $unit (auto-starts on boot until the campaign completes)" ;;
  stop)
    sudo systemctl disable --now "$unit" || true
    scripts/k8s-window.sh end ;;
  status)
    systemctl status "$unit" --no-pager -n 5 || true
    source env/env.sh; uv run --quiet llmlab campaign status "campaigns/$name.yaml" ;;
  logs) journalctl -u "$unit" -f ;;
  *) echo "usage: $0 start|stop|status|logs <campaign-name>" >&2; exit 2 ;;
esac
