#!/usr/bin/env python3
"""Convert Isaac Lab G1 home bottle-to-plate `.npz` demonstrations into a canonical 30 Hz
46-D Dual-Action-Expert LeRobot dataset (`g1_brainco_data/g1_brainco_sim_home46`).

Run with `src/openpi4OpenHLM/.venv/bin/python` (Python 3.11 with `lerobot` installed):
  env -u PYTHONPATH HF_LEROBOT_HOME=$PWD/src/isaac_sim4OpenHLM/outputs/lerobot \
    src/openpi4OpenHLM/.venv/bin/python \
    src/openpi4OpenHLM/examples/unitree_g1_brainco/convert_sim_npz_to_lerobot.py \
    --npz-dir src/isaac_sim4OpenHLM/outputs/sim_home_demos_50/npz \
    --repo-id g1_brainco_data/g1_brainco_sim_home46
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

TOTAL_DIM = 46


def create_output_dataset(repo_id: str, fps: int = 30, image_dtype: str = "image") -> LeRobotDataset:
    out_dir = HF_LEROBOT_HOME / repo_id
    if out_dir.exists():
        print(f"[Convert] Removing existing dataset directory: {out_dir}")
        shutil.rmtree(out_dir)

    features = {
        "head_image_left": {"dtype": image_dtype, "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
        "left_wrist_image": {"dtype": image_dtype, "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
        "right_wrist_image": {"dtype": image_dtype, "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
        "state": {"dtype": "float32", "shape": (TOTAL_DIM,), "names": ["state"]},
        "actions": {"dtype": "float32", "shape": (TOTAL_DIM,), "names": ["actions"]},
        "action_loss_mask": {"dtype": "float32", "shape": (TOTAL_DIM,), "names": ["action_loss_mask"]},
    }
    return LeRobotDataset.create(
        repo_id=repo_id,
        robot_type="unitree_g1_brainco",
        fps=fps,
        features=features,
        image_writer_threads=8,
        image_writer_processes=4,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack Isaac Lab .npz demos into LeRobot dataset")
    parser.add_argument("--npz-dir", type=str, required=True)
    parser.add_argument("--repo-id", type=str, default="g1_brainco_data/g1_brainco_sim_home46")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--image-storage", choices=["image", "video"], default="image")
    args = parser.parse_args()

    npz_files = sorted(Path(args.npz_dir).glob("episode_*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No episode_*.npz files found in {args.npz_dir}")

    print(f"[Convert] Found {len(npz_files)} episodes in {args.npz_dir} -> {HF_LEROBOT_HOME / args.repo_id}")
    dataset = create_output_dataset(args.repo_id, fps=args.fps, image_dtype=args.image_storage)

    all_states = []
    all_actions = []
    prompts_seen: set[str] = set()
    total_frames = 0

    for ep_i, ep_path in enumerate(npz_files):
        with np.load(ep_path, allow_pickle=True) as z:
            head = np.asarray(z["head_image_left"], dtype=np.uint8)
            lw = np.asarray(z["left_wrist_image"], dtype=np.uint8)
            rw = np.asarray(z["right_wrist_image"], dtype=np.uint8)
            state = np.asarray(z["state"], dtype=np.float32)
            actions = np.asarray(z["actions"], dtype=np.float32)
            mask = np.asarray(z["action_loss_mask"], dtype=np.float32).reshape(TOTAL_DIM)
            prompt = str(z["prompt"].item())

        n_t = state.shape[0]
        assert head.shape == (n_t, 224, 224, 3), f"Bad head shape in {ep_path}: {head.shape}"
        assert lw.shape == (n_t, 224, 224, 3), f"Bad lw shape in {ep_path}: {lw.shape}"
        assert rw.shape == (n_t, 224, 224, 3), f"Bad rw shape in {ep_path}: {rw.shape}"
        assert state.shape == (n_t, TOTAL_DIM) and actions.shape == (n_t, TOTAL_DIM)
        assert np.isfinite(state).all() and np.isfinite(actions).all(), f"NaN/Inf in {ep_path}"

        prompts_seen.add(prompt)
        all_states.append(state)
        all_actions.append(actions)
        total_frames += n_t

        for t in range(n_t):
            dataset.add_frame(
                {
                    "head_image_left": head[t],
                    "left_wrist_image": lw[t],
                    "right_wrist_image": rw[t],
                    "state": state[t],
                    "actions": actions[t],
                    "action_loss_mask": mask,
                    "task": prompt,
                }
            )
        dataset.save_episode()
        if (ep_i + 1) % 10 == 0 or (ep_i + 1) == len(npz_files):
            print(f"  Packed {ep_i + 1}/{len(npz_files)} episodes ({total_frames} frames)", flush=True)

    # Read-back verification
    print("[Verify] Re-opening LeRobotDataset to validate schema and integrity...", flush=True)
    ds_check = LeRobotDataset(args.repo_id)
    assert ds_check.num_episodes == len(npz_files), f"Expected {len(npz_files)} eps, got {ds_check.num_episodes}"
    assert ds_check.num_frames == total_frames, f"Expected {total_frames} frames, got {ds_check.num_frames}"
    sample0 = ds_check[0]
    assert tuple(sample0["state"].shape) == (TOTAL_DIM,)
    assert tuple(sample0["actions"].shape) == (TOTAL_DIM,)
    assert tuple(sample0["action_loss_mask"].shape) == (TOTAL_DIM,)

    cat_s = np.concatenate(all_states, axis=0)
    cat_a = np.concatenate(all_actions, axis=0)
    report = {
        "repo_id": args.repo_id,
        "output_dir": str(HF_LEROBOT_HOME / args.repo_id),
        "num_episodes": int(ds_check.num_episodes),
        "num_frames": int(ds_check.num_frames),
        "fps": int(args.fps),
        "prompts": sorted(prompts_seen),
        "nan_or_inf_count": int((~np.isfinite(cat_s)).sum() + (~np.isfinite(cat_a)).sum()),
        "action_stats": {
            "right_arm_rad_min_max": [round(float(cat_a[:, 8:15].min()), 4), round(float(cat_a[:, 8:15].max()), 4)],
            "right_grasp_proxy_idx15_min_max": [round(float(cat_a[:, 15].min()), 4), round(float(cat_a[:, 15].max()), 4)],
            "waist_rad_min_max": [round(float(cat_a[:, 28:31].min()), 4), round(float(cat_a[:, 28:31].max()), 4)],
            "root_rpy_yawvel_min_max": [round(float(cat_a[:, 31:34].min()), 4), round(float(cat_a[:, 31:34].max()), 4)],
            "right_hand_norm6_min_max": [round(float(cat_a[:, 40:46].min()), 4), round(float(cat_a[:, 40:46].max()), 4)],
            "right_hand_norm6_p01_p99": [
                round(float(np.percentile(cat_a[:, 40:46], 1)), 4),
                round(float(np.percentile(cat_a[:, 40:46], 99)), 4),
            ],
        },
        "state_stats": {
            "right_grasp_proxy_idx15_min_max": [round(float(cat_s[:, 15].min()), 4), round(float(cat_s[:, 15].max()), 4)],
            "right_hand_norm6_min_max": [round(float(cat_s[:, 40:46].min()), 4), round(float(cat_s[:, 40:46].max()), 4)],
        },
    }
    report_path = Path(args.npz_dir).parent / "lerobot_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[Verify] OK! Report saved to {report_path}")


if __name__ == "__main__":
    main()
