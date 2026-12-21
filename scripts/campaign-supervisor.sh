#!/usr/bin/env bash
# Unattended, reboot-safe campaign driver (run by systemd unit llmlab-campaign@<name>).
#   1. wait until GPU driver, kube1 and the AKS node are ready (2 allocatable GPUs)
#   2. open the benchmark window (bind models into kube1, taint node)
#   3. run/resume the campaign; repeat until complete
#   4. when complete: remove the taint, write logs/<name>.done, exit 0
# Gives up (exit 3, taint removed) after MAX_NO_PROGRESS consecutive attempts without a new unit.
set -uo pipefail
cd "$(dirname "$0")/.."
source env/env.sh
export KUBECONFIG=${KUBECONFIG:-$HOME/.kube/osmo-flex-admin} HF_HUB_OFFLINE=1
file=$1; name=$(basename "$file" .yaml)
NODE=${LLMLAB_NODE:-dev-h100-dual-yixing}
MAX_NO_PROGRESS=${MAX_NO_PROGRESS:-3}
mkdir -p logs
log() { echo "[supervisor $(date -u +%FT%TZ)] $*"; }
progress() { uv run --quiet llmlab campaign progress "$file" 2>/dev/null | tail -1; }

wait_ready() {
  local t=0
  until nvidia-smi -L >/dev/null 2>&1 \
     && [ "$(machinectl show kube1 -p State --value 2>/dev/null)" = running ] \
     && kubectl get node "$NODE" -o jsonpath='{.status.conditions[?(@.type=="Ready")].status}' 2>/dev/null | grep -qx True \
     && [ "$(kubectl get node "$NODE" -o jsonpath='{.status.allocatable.nvidia\.com/gpu}' 2>/dev/null)" = 2 ]; do
    (( t % 300 == 0 )) && log "waiting for GPU driver / kube1 / node Ready with 2 GPUs (${t}s)"
    sleep 15; t=$((t+15))
  done
  log "environment ready after ${t}s"
}

no_progress=0
while true; do
  read -r done total complete <<<"$(progress)"
  if [ "${complete:-0}" = 1 ]; then
    scripts/k8s-window.sh end; date -u +%FT%TZ > "logs/${name}.done"
    sudo systemctl disable "llmlab-campaign@${name}.service" >/dev/null 2>&1 || true  # no auto-start any more
    log "campaign complete (${done}/${total} units)"; exit 0
  fi
  wait_ready
  scripts/k8s-window.sh start || { log "window start failed"; sleep 60; continue; }
  log "running campaign ${name}: ${done:-0}/${total:-?} units done"
  uv run llmlab campaign run "$file" 2>&1 | tee -a "logs/${name}.log"
  rc=${PIPESTATUS[0]}
  read -r done2 _ _ <<<"$(progress)"
  log "campaign exited rc=${rc}, units ${done:-0} -> ${done2:-0}"
  if [ "${done2:-0}" -gt "${done:-0}" ]; then no_progress=0; else no_progress=$((no_progress+1)); fi
  if [ "$no_progress" -ge "$MAX_NO_PROGRESS" ]; then
    log "no progress in ${no_progress} attempts; giving up (see logs/${name}.log)"
    scripts/k8s-window.sh end; exit 3
  fi
  sleep 30
done
