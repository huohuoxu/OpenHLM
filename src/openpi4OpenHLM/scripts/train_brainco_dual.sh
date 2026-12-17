#!/usr/bin/env bash
set -euo pipefail

# Turnkey Stage 1 (50/50 Hand warmup) -> Stage 2 (75/25 Joint fine-tuning) runner
# Usage:
#   LEROBOT_HOME=/path/to/lerobot CUDA_VISIBLE_DEVICES=0 bash scripts/train_brainco_dual.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENPI_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${OPENPI_DIR}"

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-${LEROBOT_HOME:-${HOME}/.cache/huggingface/lerobot}}"
unset LEROBOT_HOME
export XLA_PYTHON_CLIENT_PREALLOCATE=false

OPENHLM_CKPT="${OPENHLM_CKPT:-${OPENPI_DIR}/../../checkpoints/12tasks_12full-teleop}"
NPROC="${NPROC:-1}"
S1_EXP="${S1_EXP:-s1_brainco_50_50}"
S2_EXP="${S2_EXP:-s2_brainco_75_25}"
S1_STEPS="${S1_STEPS:-10000}"
S2_STEPS="${S2_STEPS:-30000}"
BATCH_SIZE="${BATCH_SIZE:-128}"
WANDB_FLAG="${WANDB_FLAG:---wandb-enabled}"

echo "=== [1/3] Computing shared mask-aware norm_stats (asset_id=g1_brainco_mix46) ==="
JAX_PLATFORMS=cpu uv run scripts/compute_norm_stats.py \
  --config-name brainco_dual_s1_openhlm \
  --max-frames 500000

echo "=== [2/3] Stage 1: Hand Expert Warmup (50% WBT + 50% Tabletop, VLM+Body frozen) ==="
if [ "${NPROC}" -gt 1 ]; then
  LAUNCHER=(uv run torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC}")
else
  LAUNCHER=(uv run python)
fi

"${LAUNCHER[@]}" scripts/train_pytorch.py \
  brainco_dual_s1_openhlm \
  --exp-name "${S1_EXP}" \
  --batch-size "${BATCH_SIZE}" \
  --num-train-steps "${S1_STEPS}" \
  --pytorch-weight-path "${OPENHLM_CKPT}" \
  --no-enable-gradient-checkpointing \
  "${WANDB_FLAG}"

S1_CKPT="${OPENPI_DIR}/checkpoints/brainco_dual_s1_openhlm/${S1_EXP}/${S1_STEPS}"
echo "=== [3/3] Stage 2: Joint Body+Hand Fine-tuning (75% WBT + 25% Tabletop, layered LR) ==="
"${LAUNCHER[@]}" scripts/train_pytorch.py \
  brainco_dual_s2_openhlm \
  --exp-name "${S2_EXP}" \
  --batch-size "${BATCH_SIZE}" \
  --num-train-steps "${S2_STEPS}" \
  --pytorch-weight-path "${S1_CKPT}" \
  --no-enable-gradient-checkpointing \
  "${WANDB_FLAG}"

echo "=== Done! Final checkpoint: ${OPENPI_DIR}/checkpoints/brainco_dual_s2_openhlm/${S2_EXP}/${S2_STEPS} ==="
