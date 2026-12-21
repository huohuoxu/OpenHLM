#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAAC_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_WBC="${SRC_WBC:-/home/daji/users/xuyan/my_project/G1/GR00T-WholeBodyControl}"
DST_DIR="${ISAAC_DIR}/models/sonic_release"

mkdir -p "${DST_DIR}/pytorch" "${DST_DIR}/policy/release" "${DST_DIR}/planner/target_vel/V2"

echo "=== [1/3] Copying sonic_release PyTorch checkpoint (last.pt + config.yaml) ==="
cp -u "${SRC_WBC}/models/sonic_release/config.yaml" "${DST_DIR}/pytorch/"
cp -u "${SRC_WBC}/models/sonic_release/last.pt" "${DST_DIR}/pytorch/"

echo "=== [2/3] Copying sonic_release exported ONNX policy (model_encoder/decoder.onnx + yaml) ==="
cp -u "${SRC_WBC}/gear_sonic_deploy/policy/release/model_encoder.onnx" "${DST_DIR}/policy/release/"
cp -u "${SRC_WBC}/gear_sonic_deploy/policy/release/model_decoder.onnx" "${DST_DIR}/policy/release/"
cp -u "${SRC_WBC}/gear_sonic_deploy/policy/release/observation_config.yaml" "${DST_DIR}/policy/release/"
cp -u "${SRC_WBC}/gear_sonic_deploy/policy/release/observation_config_sonic_release.yaml" "${DST_DIR}/policy/release/"

echo "=== [3/3] Linking SONIC V2 kinematic planner ONNX (optional fallback mode) ==="
ln -sfn "${SRC_WBC}/gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx" \
  "${DST_DIR}/planner/target_vel/V2/planner_sonic.onnx"

ls -lh "${DST_DIR}/pytorch" "${DST_DIR}/policy/release" "${DST_DIR}/planner/target_vel/V2"
echo "[OK] sonic_release assets ready at ${DST_DIR}"
