#!/usr/bin/env bash
# End-to-End Tactile RL Token + 18D (12D Hand + 6D Wrist) Closed-Loop Anchored PPO Pipeline on `.172`.
#
# Designed to run directly under `.172`'s official compute registration tool (`trainreg`):
#   tmux new -s xuyan_tactile_rlt
#   trainreg run -- bash /home/daji/users/xuyan/my_project/G1/OpenHLM/src/isaac_sim4OpenHLM/scripts/run_tactile_rlt_pipeline_on_172.sh
#
# All child processes stay inside the registered process group (no `setsid`), and every stage
# automatically resumes from existing episodes/checkpoints.
#
# Configurable GPU env vars (override before `trainreg run -- ...` if needed):
#   GPU_A=6 GPU_B=3 PORT=8021 PPO_EPISODES=120 EVAL_TRIALS=10
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
GPU_A="${GPU_A:-6}"
GPU_B="${GPU_B:-3}"
PORT="${PORT:-8021}"
NUM_DEMOS="${NUM_DEMOS:-200}"
PPO_EPISODES="${PPO_EPISODES:-48}"
EVAL_TRIALS="${EVAL_TRIALS:-10}"
CRUSH_LIMIT_N="${CRUSH_LIMIT_N:-52.0}"
POLICY_CONFIG="${POLICY_CONFIG:-brainco_dual_s3_sim_home}"
if [[ -z "${BASE_VLA_DIR:-}" && -f "/tmp/xuyan_vla_ckpt_3000/model.safetensors" ]]; then BASE_VLA_DIR="/tmp/xuyan_vla_ckpt_3000"; fi
BASE_VLA_DIR="${BASE_VLA_DIR:-$REPO_ROOT/checkpoints/brainco_dual_s3_sim_home/s3_sim_home_bs64_3k/3000}"

DATA_DIR="$REPO_ROOT/src/isaac_sim4OpenHLM/outputs/sim_home_tactile_200"
CKPT_ROOT="$REPO_ROOT/checkpoints/tactile_rlt_sim_home"
STAGE1_DIR="$CKPT_ROOT/stage1_rlt"
STAGE2_FULL_DIR="$CKPT_ROOT/stage2_ppo/full_rlt_18d"
STAGE2_ABL_DIR="$CKPT_ROOT/stage2_ppo/ablation_no_rlt_18d"
EVAL_ROOT="$REPO_ROOT/src/isaac_sim4OpenHLM/outputs/eval_tactile_rlt_comparison"

mkdir -p "$DATA_DIR" "$STAGE1_DIR" "$STAGE2_FULL_DIR" "$STAGE2_ABL_DIR" "$EVAL_ROOT"

SRV_PID=""
cleanup() {
  if [[ -n "${SRV_PID:-}" ]]; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

run_isaac_py() {
  local gpu="$1"
  shift
  (
    export CONDA_PREFIX=/home/daji/users/xuyan/conda_envs/g1_isaac
    export PATH="$CONDA_PREFIX/bin:$PATH"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
    source "$CONDA_PREFIX/etc/conda/activate.d/setenv.sh"
    source "$CONDA_PREFIX/etc/conda/activate.d/torch_gomp.sh"
    cd "$REPO_ROOT"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES="$gpu"
    exec "$CONDA_PREFIX/bin/python" -u "$@"
  )
}

echo "========================================================================="
echo " Tactile RL Token + 18D Closed-Loop PPO Pipeline on .172"
echo "   GPU_A (VLA/Stage1/Collect) : $GPU_A"
echo "   GPU_B (IsaacSim/PPO/Eval)  : $GPU_B"
echo "   PORT                       : $PORT"
echo "   DATA_DIR                   : $DATA_DIR"
echo "   CKPT_ROOT                  : $CKPT_ROOT"
echo "========================================================================="

# -------------------------------------------------------------------------
# PHASE 1: Collect 200 Wide-Distribution Tactile Demos (4 parallel shards)
# -------------------------------------------------------------------------
EXISTING_NPZ=$(find "$DATA_DIR/npz" -maxdepth 1 -name "episode_*.npz" 2>/dev/null | wc -l || true)
echo "[Phase 1] Existing tactile demos: ${EXISTING_NPZ}/${NUM_DEMOS}"
if [[ "$EXISTING_NPZ" -lt "$NUM_DEMOS" ]]; then
  MISSING_CNT=$((NUM_DEMOS - EXISTING_NPZ))
  if [[ "$MISSING_CNT" -le 12 ]]; then
    echo "[Phase 1] Backfilling ${MISSING_CNT} missing slot(s) on GPU $GPU_B with --max-retries-per-slot 20..."
    run_isaac_py "$GPU_B" src/isaac_sim4OpenHLM/scripts/collect_home_bottle_to_plate_demos.py       --mode collect --num-episodes "$NUM_DEMOS" --seed 2026 --slot-start 0 --slot-end "$NUM_DEMOS"       --max-retries-per-slot 20 --out-dir "$DATA_DIR" --device cuda:0 --headless --resume       2>&1 | tee "$DATA_DIR/phase1_backfill.log"
  else
  echo "[Phase 1] Launching 4 parallel collection shards across GPU $GPU_A & GPU $GPU_B (auto --resume)..."
  run_isaac_py "$GPU_A" src/isaac_sim4OpenHLM/scripts/collect_home_bottle_to_plate_demos.py \
    --mode collect --num-episodes "$NUM_DEMOS" --seed 2026 --slot-start 0 --slot-end 50 \
    --out-dir "$DATA_DIR" --device cuda:0 --headless --resume > "$DATA_DIR/phase1_s0.log" 2>&1 &
  P0=$!
  run_isaac_py "$GPU_A" src/isaac_sim4OpenHLM/scripts/collect_home_bottle_to_plate_demos.py \
    --mode collect --num-episodes "$NUM_DEMOS" --seed 2026 --slot-start 50 --slot-end 100 \
    --out-dir "$DATA_DIR" --device cuda:0 --headless --resume > "$DATA_DIR/phase1_s1.log" 2>&1 &
  P1=$!
  run_isaac_py "$GPU_B" src/isaac_sim4OpenHLM/scripts/collect_home_bottle_to_plate_demos.py \
    --mode collect --num-episodes "$NUM_DEMOS" --seed 2026 --slot-start 100 --slot-end 150 \
    --out-dir "$DATA_DIR" --device cuda:0 --headless --resume > "$DATA_DIR/phase1_s2.log" 2>&1 &
  P2=$!
  run_isaac_py "$GPU_B" src/isaac_sim4OpenHLM/scripts/collect_home_bottle_to_plate_demos.py \
    --mode collect --num-episodes "$NUM_DEMOS" --seed 2026 --slot-start 150 --slot-end 200 \
    --out-dir "$DATA_DIR" --device cuda:0 --headless --resume > "$DATA_DIR/phase1_s3.log" 2>&1 &
  P3=$!

  wait "$P0" "$P1" "$P2" "$P3"
  fi
fi

if [[ -f "$DATA_DIR/tactile_dataset_audit.json" && "$EXISTING_NPZ" -ge "$NUM_DEMOS" ]]; then
  echo "[Phase 1] Reusing passed dataset audit: $(cat "$DATA_DIR/tactile_dataset_audit.json" | tr -d '\n')"
else
echo "[Phase 1] Validating all ${NUM_DEMOS} tactile .npz episodes..."
"$REPO_ROOT/src/openpi4OpenHLM/.venv/bin/python" - <<AUDIT_PY
import glob, json, numpy as np
from pathlib import Path
files = sorted(glob.glob("${DATA_DIR}/npz/episode_*.npz"))
print(f"Found {len(files)} episode .npz files")
assert len(files) >= ${NUM_DEMOS}, f"Expected ${NUM_DEMOS} episodes, got {len(files)}"
contact_eps, max_forces, total_frames = 0, [], 0
for f in files:
    d = np.load(f, allow_pickle=False)
    for k in ("state", "actions", "tactile_10"):
        arr = d[k]
        assert np.isfinite(arr).all(), f"NaN/Inf in {f}:{k}"
    tac = d["tactile_10"]
    total_frames += int(tac.shape[0])
    mf = float(tac.max())
    max_forces.append(mf)
    if (tac > 0.05).any():
        contact_eps += 1
summary = {
    "num_episodes": len(files),
    "total_frames_30hz": total_frames,
    "episodes_with_contact": contact_eps,
    "median_peak_force_n": round(float(np.median(max_forces)), 2),
    "q95_peak_force_n": round(float(np.quantile(max_forces, 0.95)), 2),
}
Path("${DATA_DIR}/tactile_dataset_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("Dataset audit PASS:", json.dumps(summary))
AUDIT_PY
fi

# -------------------------------------------------------------------------
# PHASE 2: Stage-1 Whole-Body RL Token Encoder-Decoder Training
# -------------------------------------------------------------------------
if [[ ! -f "$STAGE1_DIR/rlt_encoder.pt" ]] || [[ "${FORCE_STAGE1:-0}" == "1" ]]; then
  echo "[Phase 2] Training Stage-1 Whole-Body RL Token Encoder-Decoder on GPU $GPU_A..."
  (
    unset PYTHONPATH
    cd "$REPO_ROOT/src/openpi4OpenHLM"
    JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=8 \
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_A" \
      .venv/bin/python -u scripts/train_tactile_rl_token.py \
        --data-dir "$DATA_DIR" \
        --policy-config "$POLICY_CONFIG" \
        --policy-dir "$BASE_VLA_DIR" \
        --out-dir "$STAGE1_DIR" \
        --frame-stride 5 --extract-batch-size 12 \
        --epochs 60 --batch-size 128 --lr 3e-4
  ) 2>&1 | tee "$STAGE1_DIR/stage1_train.log"
else
  echo "[Phase 2] Reusing existing $STAGE1_DIR/rlt_encoder.pt"
fi

# -------------------------------------------------------------------------
# Start Frozen Base VLA + Stage-1 Whole-Body RL Token Server on GPU_A
# -------------------------------------------------------------------------
SRV_LOG="$CKPT_ROOT/vla_rlt_server.log"
echo "[Server] Starting Frozen VLA + RL Token server on GPU $GPU_A port $PORT..."
(
  unset PYTHONPATH
  cd "$REPO_ROOT/src/openpi4OpenHLM"
  JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=8 \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_A" \
    exec .venv/bin/python scripts/serve_policy.py \
      --port "$PORT" --num-steps 10 \
      --rlt-checkpoint "$STAGE1_DIR/rlt_encoder.pt" \
      policy:checkpoint \
      --policy.config="$POLICY_CONFIG" \
      --policy.dir="$BASE_VLA_DIR"
) > "$SRV_LOG" 2>&1 &
SRV_PID=$!

SRV_READY=0
for i in $(seq 1 900); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "ERROR: VLA+RLT server exited early! Tail of $SRV_LOG:"
    tail -n 30 "$SRV_LOG"
    exit 1
  fi
  if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', $PORT), 1); s.close()" 2>/dev/null; then
    echo "[Server] VLA + RL Token server ready on 127.0.0.1:$PORT after ${i}s"
    SRV_READY=1
    break
  fi
  sleep 1
done
if [[ "$SRV_READY" != "1" ]]; then
  echo "ERROR: VLA+RLT server did not bind port $PORT within 900s! Tail of $SRV_LOG:"
  tail -n 30 "$SRV_LOG"
  exit 1
fi

# -------------------------------------------------------------------------
# PHASE 3: Stage-2 True Camera-Rendered Closed-Loop 18D Anchored PPO
# -------------------------------------------------------------------------
if [[ ! -f "$STAGE2_FULL_DIR/best.pt" ]] || [[ "${FORCE_STAGE2:-0}" == "1" ]]; then
  echo "[Phase 3A] Training FULL (Whole-Body RL Token + 18D Tactile Residual PPO) on GPU $GPU_B..."
  run_isaac_py "$GPU_B" src/isaac_sim4OpenHLM/scripts/train_closedloop_tactile_ppo.py \
    --headless --enable_cameras --device cuda:0 \
    --host 127.0.0.1 --port "$PORT" \
    --tactile_calib "$STAGE1_DIR/tactile_calib.json" \
    --save_dir "$STAGE2_FULL_DIR" \
    --num_episodes "$PPO_EPISODES" --update_every_episodes 4 --ppo_epochs 4 --anchor_coef 0.20 --lr 5e-5 --max_sonic_ticks 900 \
    --contact_challenge_prob 0.60 --crush_force_limit_n "$CRUSH_LIMIT_N" \
    --seed 4026 2>&1 | tee "$STAGE2_FULL_DIR/stage2_full_ppo.log"
  test -f "$STAGE2_FULL_DIR/best.pt" || { echo "ERROR: Phase 3A did not produce best.pt!"; exit 1; }
else
  echo "[Phase 3A] Reusing existing $STAGE2_FULL_DIR/best.pt"
fi

if [[ ! -f "$STAGE2_ABL_DIR/best.pt" ]] || [[ "${FORCE_STAGE2:-0}" == "1" ]]; then
  echo "[Phase 3B] Training ABLATION (e_rl=0 + 18D Tactile Residual PPO) on GPU $GPU_B..."
  run_isaac_py "$GPU_B" src/isaac_sim4OpenHLM/scripts/train_closedloop_tactile_ppo.py \
    --headless --enable_cameras --device cuda:0 \
    --host 127.0.0.1 --port "$PORT" \
    --tactile_calib "$STAGE1_DIR/tactile_calib.json" \
    --save_dir "$STAGE2_ABL_DIR" \
    --ablate_zero_rlt \
    --num_episodes "$PPO_EPISODES" --update_every_episodes 4 --ppo_epochs 4 --anchor_coef 0.20 --lr 5e-5 --max_sonic_ticks 900 \
    --contact_challenge_prob 0.60 --crush_force_limit_n "$CRUSH_LIMIT_N" \
    --seed 4026 2>&1 | tee "$STAGE2_ABL_DIR/stage2_abl_ppo.log"
  test -f "$STAGE2_ABL_DIR/best.pt" || { echo "ERROR: Phase 3B did not produce best.pt!"; exit 1; }
else
  echo "[Phase 3B] Reusing existing $STAGE2_ABL_DIR/best.pt"
fi

# -------------------------------------------------------------------------
# PHASE 4: 3-Way Same-Seed Closed-Loop Evaluation (Standard + Contact-Challenge)
# -------------------------------------------------------------------------
echo "[Phase 4] Running 3-Way Same-Seed Closed-Loop Evaluation (seed=9001, ${EVAL_TRIALS} trials each)..."

run_eval_case() {
  local name="$1"
  shift
  echo "  -> Running eval: $name"
  run_isaac_py "$GPU_B" src/isaac_sim4OpenHLM/scripts/eval_vla_home_multi_trial.py \
    --headless --enable_cameras --device cuda:0 \
    --host 127.0.0.1 --port "$PORT" \
    --num_trials "$EVAL_TRIALS" --seed 9001 --max_sonic_ticks 1100 \
    --exp_name "$name" --out_dir "$EVAL_ROOT/$name" "$@" \
    2>&1 | tee "$EVAL_ROOT/${name}.log"
}

run_eval_case "base_vla_standard"
run_eval_case "base_vla_challenge" --contact_challenge --crush_force_limit_n "$CRUSH_LIMIT_N"

run_eval_case "ablation_no_rlt_standard" --residual_ckpt "$STAGE2_ABL_DIR/best.pt" --ablate_zero_rlt
run_eval_case "ablation_no_rlt_challenge" --residual_ckpt "$STAGE2_ABL_DIR/best.pt" --ablate_zero_rlt --contact_challenge --crush_force_limit_n "$CRUSH_LIMIT_N"

run_eval_case "full_rlt_18d_standard" --residual_ckpt "$STAGE2_FULL_DIR/best.pt"
run_eval_case "full_rlt_18d_challenge" --residual_ckpt "$STAGE2_FULL_DIR/best.pt" --contact_challenge --crush_force_limit_n "$CRUSH_LIMIT_N"

"$REPO_ROOT/src/openpi4OpenHLM/.venv/bin/python" - <<CMP_PY
import json
from pathlib import Path
root = Path("${EVAL_ROOT}")
cases = [
    "base_vla_standard", "ablation_no_rlt_standard", "full_rlt_18d_standard",
    "base_vla_challenge", "ablation_no_rlt_challenge", "full_rlt_18d_challenge",
]
table = {}
for c in cases:
    p = root / c / "summary.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        table[c] = {
            "completed": d.get("completed_trials", 0),
            "success_rate": d.get("success_rate", 0.0),
            "clean_no_crush_success_rate": d.get("clean_no_crush_success_rate", d.get("success_rate", 0.0)),
            "lifted_count": d.get("lifted_count", 0),
            "dropped_after_lift_count": d.get("dropped_after_lift_count", 0),
            "crush_violated_count": d.get("crush_violated_count", 0),
            "mean_max_tactile_n": d.get("mean_max_tactile_n", 0.0),
            "not_fallen_count": d.get("not_fallen_count", 0),
        }
out = root / "comparison_summary.json"
out.write_text(json.dumps(table, indent=2, ensure_ascii=False), encoding="utf-8")
print("=== 3-WAY COMPARISON SUMMARY ===")
print(json.dumps(table, indent=2, ensure_ascii=False))
CMP_PY

echo "========================================================================="
echo " ALL 4 PHASES COMPLETE!"
echo " Next: sync datasets & checkpoints to .151 via:"
echo "   SSH_PASS_151=... bash $REPO_ROOT/src/isaac_sim4OpenHLM/scripts/sync_tactile_artifacts_to_151.sh"
echo "========================================================================="
