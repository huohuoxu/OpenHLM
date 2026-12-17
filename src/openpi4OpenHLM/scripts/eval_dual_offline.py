"""Offline open-loop evaluation for Dual-Action-Expert (Body 34D + Hand 12D) checkpoints.

Evaluates physical-unit (unnormalized) predictions on `g1_brainco_wbt46_val` and/or
`g1_brainco_tabletop46_val`, breaking down MSE by body group and verifying that `thumb_lat`
retains active 6-DoF variance (not collapsed to 1-DoF trigger closure).
"""

from __future__ import annotations

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
import numpy as np
import tqdm
import tyro

from openpi.policies import brainco_layout, policy_config as _policy_config
from openpi.training import config as _config


def _eval_one_repo(policy, repo_id: str, max_samples: int, action_horizon: int) -> dict[str, float]:
    meta = LeRobotDatasetMetadata(repo_id)
    ds = LeRobotDataset(
        repo_id,
        delta_timestamps={"actions": [t / meta.fps for t in range(action_horizon)]},
    )
    n = len(ds)
    if n == 0:
        raise ValueError(f"Validation dataset {repo_id} is empty.")
    step = max(1, n // max_samples)
    idxs = list(range(0, n, step))[:max_samples]

    errs_sq: list[np.ndarray] = []
    pred_hands: list[np.ndarray] = []
    gt_hands: list[np.ndarray] = []

    for i in tqdm.tqdm(idxs, desc=f"Eval {repo_id}"):
        item = ds[i]
        task_idx = int(item["task_index"])
        prompt = meta.tasks.get(task_idx, "perform the task")
        obs = {
            "observation/head_image_left": item["head_image_left"].numpy(),
            "observation/left_wrist_image": item["left_wrist_image"].numpy(),
            "observation/right_wrist_image": item["right_wrist_image"].numpy(),
            "observation/state": item["state"].numpy(),
            "prompt": prompt,
        }
        pred = np.asarray(policy.infer(obs)["actions"], dtype=np.float32)[:, : brainco_layout.TOTAL_DIM]
        gt = item["actions"].numpy().astype(np.float32)[:, : brainco_layout.TOTAL_DIM]
        errs_sq.append((pred - gt) ** 2)
        pred_hands.append(pred[:, brainco_layout.HAND_SLICE])
        gt_hands.append(gt[:, brainco_layout.HAND_SLICE])

    sq = np.stack(errs_sq, axis=0)  # [N, T, 46]
    ph = np.stack(pred_hands, axis=0)  # [N, T, 12]
    gh = np.stack(gt_hands, axis=0)

    metrics = {
        "mse_left_arm": float(sq[..., brainco_layout.LEFT_ARM_SLICE].mean()),
        "mse_right_arm": float(sq[..., brainco_layout.RIGHT_ARM_SLICE].mean()),
        "mse_grasp_proxy": float(sq[..., [brainco_layout.GRIP_L_IDX, brainco_layout.GRIP_R_IDX]].mean()),
        "mse_legs": float(sq[..., 16:28].mean()),
        "mse_waist": float(sq[..., brainco_layout.WAIST_SLICE].mean()),
        "mse_root": float(sq[..., brainco_layout.ROOT_SLICE].mean()),
        "mse_hand_12d": float(sq[..., brainco_layout.HAND_SLICE].mean()),
        "mse_thumb_lat": float(sq[..., [35, 41]].mean()),
        "pred_thumb_lat_std": float(ph[..., [1, 7]].std()),
        "gt_thumb_lat_std": float(gh[..., [1, 7]].std()),
    }
    return metrics


def main(
    checkpoint_dir: str,
    *,
    config_name: str = "brainco_dual_s2_openhlm",
    wbt_val_repo: str = "xuyan/g1_brainco_wbt46_val",
    tabletop_val_repo: str = "xuyan/g1_brainco_tabletop46_val",
    max_samples: int = 32,
    device: str = "cuda:0",
) -> None:
    train_cfg = _config.get_config(config_name)
    policy = _policy_config.create_trained_policy(train_cfg, checkpoint_dir, pytorch_device=device)

    for label, repo in (("WBT_VAL", wbt_val_repo), ("TABLETOP_VAL", tabletop_val_repo)):
        if not repo:
            continue
        metrics = _eval_one_repo(policy, repo, max_samples=max_samples, action_horizon=train_cfg.model.action_horizon)
        print(f"\n=== {label} ({repo}) ===")
        for k, v in metrics.items():
            print(f"  {k:22s}: {v:.6f}")


if __name__ == "__main__":
    tyro.cli(main)
