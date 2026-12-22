#!/usr/bin/env bash
# One-command launcher: starts the OpenPI Dual-Action-Expert VLA WebSocket server
# (Body 34D + Hand 12D) on VLA_GPU and runs the Isaac Lab + 50 Hz sonic_release +
# Revo2 Direct Hand Driver closed-loop evaluation on SIM_GPU.
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
VLA_GPU="${VLA_GPU:-4}"
SIM_GPU="${SIM_GPU:-3}"
PORT="${PORT:-8012}"
POLICY_CONFIG="${POLICY_CONFIG:-brainco_dual_s3_sim_home}"
POLICY_DIR="${POLICY_DIR:-$REPO_ROOT/checkpoints/brainco_dual_s3_sim_home/s3_sim_home_bs64_3k/3000}"
SCENE_PRESET="${SCENE_PRESET:-tabletop_reach}"
INSTRUCTION="${INSTRUCTION:-Pick up the bottle on the table and place it on the plate.}"
MAX_SONIC_TICKS="${MAX_SONIC_TICKS:-400}"
EXP_NAME="${EXP_NAME:-eval_s2_40k_closedloop}"
SRV_LOG="${SRV_LOG:-/tmp/openpi_vla_server_${PORT}.log}"

cleanup() {
  if [[ -n "${SRV_PID:-}" ]]; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [[ -f "$POLICY_DIR/model.safetensors" ]]; then
  echo "=== Pre-warming $POLICY_DIR/model.safetensors into OS page cache ==="
  dd if="$POLICY_DIR/model.safetensors" of=/dev/null bs=16M status=none || true
fi

echo "=== Starting OpenPI Dual-Expert VLA Server ==="
echo "  config : $POLICY_CONFIG"
echo "  dir    : $POLICY_DIR"
echo "  gpu    : $VLA_GPU | port: $PORT | log: $SRV_LOG"
(
  unset PYTHONPATH; cd "$REPO_ROOT/src/openpi4OpenHLM"
  JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$VLA_GPU" \
    exec .venv/bin/python scripts/serve_policy.py \
      --port "$PORT" --num-steps 10 \
      policy:checkpoint \
      --policy.config="$POLICY_CONFIG" \
      --policy.dir="$POLICY_DIR"
) > "$SRV_LOG" 2>&1 &
SRV_PID=$!

for i in $(seq 1 240); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "ERROR: serve_policy.py exited early! See $SRV_LOG:"
    cat "$SRV_LOG"
    exit 1
  fi
  if python3 -c "import socket; s=socket.create_connection((\"127.0.0.1\", $PORT), 1); s.close()" 2>/dev/null; then
    echo "VLA server ready on 127.0.0.1:$PORT after ${i}s"
    break
  fi
  sleep 1
done

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /home/daji/miniconda3/etc/profile.d/conda.sh
conda activate /home/daji/users/xuyan/conda_envs/g1_isaac
cd "$REPO_ROOT/src/isaac_sim4OpenHLM"

echo "=== Running Isaac Lab + 50 Hz sonic_release + Revo2 Closed-Loop Eval ==="
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$SIM_GPU" python scripts/eval_vla_sonic_closedloop.py \
  --headless --enable_cameras \
  --policy_mode websocket --host 127.0.0.1 --port "$PORT" \
  --scene_preset "$SCENE_PRESET" \
  --instruction "$INSTRUCTION" \
  --max_sonic_ticks "$MAX_SONIC_TICKS" \
  --exp_name "$EXP_NAME" "$@"
