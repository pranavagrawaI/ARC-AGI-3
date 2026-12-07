#!/usr/bin/env bash
# Launch (or resume) the full 25-game x 3-seed OLMo-2-0425-1B ARC-AGI-3 sweep as a
# persistent systemd --user transient service bounded to 10 GiB host RAM (no swap).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
UNIT="olmo-arc3-larger-gameset"
LOG_DIR="$REPO_ROOT/results/olmo_larger_gameset"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/log.txt"

if systemctl --user is-active --quiet "$UNIT.service"; then
  echo "Service $UNIT.service is already running."
  systemctl --user status --no-pager "$UNIT.service" || true
  exit 0
fi

systemctl --user reset-failed "$UNIT.service" 2>/dev/null || true

systemd-run --user \
  --unit="$UNIT" \
  --description="OLMo-2-0425-1B ARC-AGI-3 25-game x 3-seed sweep" \
  --working-directory="$REPO_ROOT" \
  --setenv=HF_HUB_OFFLINE=1 \
  --setenv=MPLCONFIGDIR=/tmp/matplotlib \
  -p MemoryMax=10G \
  -p MemorySwapMax=0 \
  -p Nice=10 \
  -p StandardOutput="append:$LOG_FILE" \
  -p StandardError="append:$LOG_FILE" \
  "$REPO_ROOT/.venv/bin/python" -u "$REPO_ROOT/analysis/olmo-larger-gameset/runner.py" \
    --config "$REPO_ROOT/analysis/olmo-larger-gameset/configs/olmo2_1b_full25.json"

echo "Started systemd user unit: $UNIT.service"
echo "Monitor log:    tail -f $LOG_FILE"
echo "Monitor status: systemctl --user status $UNIT.service"
echo "Stop job:       systemctl --user stop $UNIT.service"
