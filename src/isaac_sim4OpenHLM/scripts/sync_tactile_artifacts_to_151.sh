#!/usr/bin/env bash
# Archive tactile demo dataset, Stage-1/2 checkpoints, and 3-way evaluation outputs
# from `.172` to `.151` `/data/nvme/LLM1/xuyan/G1_OpenHLM/`.
#
# Credentials are NEVER hardcoded; pass SSH_PASS_151 via environment variable (or use SSH keys):
#   SSH_PASS_151=... bash src/isaac_sim4OpenHLM/scripts/sync_tactile_artifacts_to_151.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
REMOTE_HOST="${REMOTE_HOST:-LLM1@172.17.27.151}"
REMOTE_BASE="${REMOTE_BASE:-/data/nvme/LLM1/xuyan/G1_OpenHLM}"

DATA_SRC="$REPO_ROOT/src/isaac_sim4OpenHLM/outputs/sim_home_tactile_200"
CKPT_SRC="$REPO_ROOT/checkpoints/tactile_rlt_sim_home"
EVAL_SRC="$REPO_ROOT/src/isaac_sim4OpenHLM/outputs/eval_tactile_rlt_comparison"

RSYNC_SSH="ssh -o StrictHostKeyChecking=no"
if [[ -n "${SSH_PASS_151:-}" ]]; then
  RSYNC_PREFIX=(sshpass -e)
  export SSHPASS="$SSH_PASS_151"
else
  RSYNC_PREFIX=()
fi

"${RSYNC_PREFIX[@]}" ssh -o StrictHostKeyChecking=no "$REMOTE_HOST" \
  "mkdir -p '$REMOTE_BASE/datasets/raw/sim_home_tactile_200' '$REMOTE_BASE/models/runs/tactile_rlt_sim_home/eval_tactile_rlt_comparison'"

if [[ -d "$DATA_SRC" ]]; then
  echo "=== Syncing dataset sim_home_tactile_200 -> $REMOTE_HOST:$REMOTE_BASE/datasets/raw/sim_home_tactile_200/ ==="
  "${RSYNC_PREFIX[@]}" rsync -av --info=progress2 -e "$RSYNC_SSH" \
    --exclude="*.tmp.npz" --exclude="*.log" \
    "$DATA_SRC/" "$REMOTE_HOST:$REMOTE_BASE/datasets/raw/sim_home_tactile_200/"
fi

if [[ -d "$CKPT_SRC" ]]; then
  echo "=== Syncing Stage-1 & Stage-2 checkpoints -> $REMOTE_HOST:$REMOTE_BASE/models/runs/tactile_rlt_sim_home/ ==="
  "${RSYNC_PREFIX[@]}" rsync -av --info=progress2 -e "$RSYNC_SSH" \
    --exclude="latent_cache/" --exclude="*.tmp.pt" \
    "$CKPT_SRC/" "$REMOTE_HOST:$REMOTE_BASE/models/runs/tactile_rlt_sim_home/"
fi

if [[ -d "$EVAL_SRC" ]]; then
  echo "=== Syncing 3-way evaluation outputs -> $REMOTE_HOST:$REMOTE_BASE/models/runs/tactile_rlt_sim_home/eval_tactile_rlt_comparison/ ==="
  "${RSYNC_PREFIX[@]}" rsync -av --info=progress2 -e "$RSYNC_SSH" \
    --exclude="*.raw.mp4" \
    "$EVAL_SRC/" "$REMOTE_HOST:$REMOTE_BASE/models/runs/tactile_rlt_sim_home/eval_tactile_rlt_comparison/"
fi

echo "=== Sync to .151 complete ==="
