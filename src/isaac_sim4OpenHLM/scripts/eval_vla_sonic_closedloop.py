#!/usr/bin/env python3
"""End-to-End Closed-Loop Evaluation: Dual-Action-Expert VLA <-> Isaac Lab + 50 Hz SONIC (`sonic_release`) + Revo2.

Scene:
  - White/light-gray 4-legged table (`lab_table.usda`, z=0.74 m)
  - Textured water bottle (`bottled_water_rigid.usda`) & white dark-rimmed ceramic plate (`ceramic_plate.usda`) on table
  - Dark charcoal 3-tier supermarket display shelf (`supermarket_shelf.usda`) next to table on the left

Usage:
  # 1. Static scene & SONIC balance sanity check (no VLA server needed)
  CUDA_VISIBLE_DEVICES=3 /home/daji/users/xuyan/conda_envs/g1_isaac/bin/python \
      src/isaac_sim4OpenHLM/scripts/eval_vla_sonic_closedloop.py \
      --headless --enable_cameras --policy_mode hold_pose --max_sonic_ticks 150

  # 2. Real Dual-Action-Expert VLA (e.g., s2_brainco_bs32_40000 served via serve_policy.py)
  CUDA_VISIBLE_DEVICES=4 /home/daji/users/xuyan/conda_envs/g1_isaac/bin/python \
      src/isaac_sim4OpenHLM/scripts/eval_vla_sonic_closedloop.py \
      --headless --enable_cameras --policy_mode websocket --host 127.0.0.1 --port 8011 \
      --scene_preset tabletop_reach \
      --instruction "Pick up the bottle on the table and place it on the plate." \
      --max_sonic_ticks 400
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, "/home/daji/users/xuyan/my_project/G1/OpenHLM/src")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Closed-loop Dual-Expert VLA + SONIC release eval in Isaac Lab")
parser.add_argument("--policy_mode", type=str, default="websocket", choices=["websocket", "hold_pose"])
parser.add_argument("--host", type=str, default="127.0.0.1")
parser.add_argument("--port", type=int, default=8011)
parser.add_argument("--scene_preset", type=str, default="tabletop_reach", choices=["tabletop_reach", "loco_walk_up"])
parser.add_argument("--policy_variant", type=str, default="release", choices=["release", "sonic_v1_1", "low_latency"])
parser.add_argument("--cpu_ort", action="store_true")
parser.add_argument("--randomize_objects", action="store_true")
parser.add_argument(
    "--instruction",
    type=str,
    default="Pick up the bottle on the table and place it on the plate.",
)
parser.add_argument("--max_sonic_ticks", type=int, default=400, help="Total 50 Hz ticks (400 = 8.0 s)")
parser.add_argument(
    "--open_loop_sonic_ticks",
    type=int,
    default=25,
    help="50 Hz ticks per VLA query (25 = 0.50 s = 15 frames @ 30 Hz)",
)
parser.add_argument("--settle_ticks", type=int, default=50, help="50 Hz settle ticks before VLA starts")
parser.add_argument("--blend_frames", type=int, default=5, help="50 Hz cross-fade ticks between VLA chunks")
parser.add_argument("--exp_name", type=str, default="eval_s2_40000")
parser.add_argument(
    "--out_dir",
    type=str,
    default="/home/daji/users/xuyan/my_project/G1/OpenHLM/src/isaac_sim4OpenHLM/outputs",
)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Imports below require a running SimulationApp."""

import cv2
import numpy as np

from isaac_sim4OpenHLM.clients.openpi_ws_client import (
    HoldPosePolicyClient,
    OpenPIWebsocketClient,
    resize_with_pad_rgb,
)
from isaac_sim4OpenHLM.envs.g1_table_shelf_env import (
    G1TableShelfEvalCfg,
    G1TableShelfEvalEnv,
)


def _label_tile(rgb: np.ndarray, title: str, subtitle: str | None = None, size: tuple[int, int] = (480, 360)) -> np.ndarray:
    bgr = cv2.cvtColor(cv2.resize(rgb, size), cv2.COLOR_RGB2BGR)
    box_h = 48 if subtitle else 28
    cv2.rectangle(bgr, (0, 0), (size[0], box_h), (0, 0, 0), -1)
    cv2.putText(bgr, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(bgr, subtitle, (8, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 255, 220), 1, cv2.LINE_AA)
    return bgr


def _compose_4view(obs: dict, hud_text: str) -> np.ndarray:
    m = obs["metrics"]
    t_h = _label_tile(
        obs["head_image_left"],
        "head_camera (VLA base_0_rgb)",
        f"t={m['sim_time_s']:.2f}s  pelvis_z={m['pelvis_pos'][2]:.3f}m  up_z={m['up_z']:.3f}",
    )
    h12 = m["hand_norm_12"]
    t_lw = _label_tile(
        obs["left_wrist_image"],
        "left_wrist_camera (Palm-Inward)",
        f"L_hand_norm mean={np.mean(h12[:6]):.2f}  tactile_max={m['tactile_max_n']:.2f}N",
    )
    t_rw = _label_tile(
        obs["right_wrist_image"],
        "right_wrist_camera (Palm-Inward)",
        f"R_hand_norm mean={np.mean(h12[6:12]):.2f}  bottle_lift={m['bottle_lift_m']:+.3f}m",
    )
    t_3p = _label_tile(
        obs["third_person_image"],
        "3rd-Person (Table, Bottle, Plate, Shelf)",
        f"d(bottle,plate)={m['bottle_to_plate_xy_m']:.3f}m  d(bottle,shelf)={m['bottle_to_shelf_xy_m']:.3f}m",
    )
    grid = np.vstack([np.hstack([t_h, t_lw]), np.hstack([t_rw, t_3p])])  # (720, 960, 3)
    # Bottom status banner
    bar = np.zeros((36, grid.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, hud_text[:115], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([grid, bar])  # (756, 960, 3)


def main() -> None:
    os.makedirs(args_cli.out_dir, exist_ok=True)
    env_cfg = G1TableShelfEvalCfg(
        scene_preset=args_cli.scene_preset,
        policy_variant=args_cli.policy_variant,
        use_gpu_sonic=not args_cli.cpu_ort,
        load_planner=False,
        randomize_objects=args_cli.randomize_objects,
        seed=args_cli.seed,
        device=args_cli.device,
    )
    env = G1TableShelfEvalEnv(env_cfg)
    print(
        f"=== G1TableShelfEvalEnv ready | scene={args_cli.scene_preset} | "
        f"SONIC={args_cli.policy_variant} ({env.wbc.resolved_deploy_root}) ==="
    )

    if args_cli.policy_mode == "websocket":
        client = OpenPIWebsocketClient(host=args_cli.host, port=args_cli.port, timeout_s=180.0, retries=60)
        print(f"=== Connected to OpenPI Dual-Expert VLA server ws://{args_cli.host}:{args_cli.port} ===")
    else:
        client = HoldPosePolicyClient(horizon=50)
        print("=== Using HoldPosePolicyClient (standing & scene sanity check) ===")

    obs = env.reset(settle_ticks=args_cli.settle_ticks)
    init_snap_path = os.path.join(args_cli.out_dir, f"{args_cli.exp_name}_init_4views.png")
    cv2.imwrite(init_snap_path, _compose_4view(obs, f"[INIT] Prompt: {args_cli.instruction}"))
    print(f"Saved initial 4-view scene snapshot: {init_snap_path}")

    video_path = os.path.join(args_cli.out_dir, f"{args_cli.exp_name}_closedloop.mp4")
    vw = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (960, 756))

    vla_latencies_ms: list[float] = []
    sonic_means_ms: list[float] = []
    min_up_z = obs["metrics"]["up_z"]
    min_pelvis_z = obs["metrics"]["pelvis_pos"][2]
    max_bottle_lift = obs["metrics"]["bottle_lift_m"]
    min_bottle_plate_xy = obs["metrics"]["bottle_to_plate_xy_m"]
    max_tactile_n = obs["metrics"]["tactile_max_n"]
    hand_cmd_min = np.ones(12)
    hand_cmd_max = np.zeros(12)
    body_cmd_range = 0.0
    keyframes: list[np.ndarray] = []

    num_chunks = max(1, (args_cli.max_sonic_ticks + args_cli.open_loop_sonic_ticks - 1) // args_cli.open_loop_sonic_ticks)
    chunks_done = 0
    fell = False

    try:
        for chunk_idx in range(num_chunks):
            req = {
                "observation/head_image_left": resize_with_pad_rgb(obs["head_image_left"], 224, 224),
                "observation/left_wrist_image": resize_with_pad_rgb(obs["left_wrist_image"], 224, 224),
                "observation/right_wrist_image": resize_with_pad_rgb(obs["right_wrist_image"], 224, 224),
                "observation/state": obs["state"].astype(np.float32),
                "prompt": args_cli.instruction,
            }
            t0 = time.perf_counter()
            resp = client.infer(req)
            vla_ms = (time.perf_counter() - t0) * 1000.0
            vla_latencies_ms.append(vla_ms)

            actions_46 = np.asarray(resp["actions"], dtype=np.float32)
            assert actions_46.ndim == 2 and actions_46.shape[1] >= 46, f"Bad VLA action shape: {actions_46.shape}"
            hand_cmd_min = np.minimum(hand_cmd_min, actions_46[:, 34:46].min(axis=0))
            hand_cmd_max = np.maximum(hand_cmd_max, actions_46[:, 34:46].max(axis=0))
            body_cmd_range = max(body_cmd_range, float(np.ptp(actions_46[:, 0:34])))

            remaining = args_cli.max_sonic_ticks - (chunk_idx * args_cli.open_loop_sonic_ticks)
            ticks_this = min(args_cli.open_loop_sonic_ticks, remaining)

            def _record_cb(tick_id: int, st_after: dict, step_info: dict):
                snap_obs = {
                    "head_image_left": env._read_camera_rgb("head_camera"),
                    "left_wrist_image": env._read_camera_rgb("left_wrist_camera"),
                    "right_wrist_image": env._read_camera_rgb("right_wrist_camera"),
                    "third_person_image": env._read_camera_rgb("third_person_camera"),
                    "metrics": {
                        "sim_time_s": tick_id * env.control_dt,
                        "pelvis_pos": st_after["root_pos"].tolist(),
                        "up_z": st_after["up_z"],
                        "bottle_lift_m": float(st_after["bottle_pos"][2] - env._bottle_init_pos[2]),
                        "bottle_to_plate_xy_m": float(np.linalg.norm(st_after["bottle_pos"][:2] - st_after["plate_pos"][:2])),
                        "bottle_to_shelf_xy_m": float(np.linalg.norm(st_after["bottle_pos"][:2] - env.shelf_mid_center[:2])),
                        "hand_norm_12": st_after["hand_norm_12"].tolist(),
                        "tactile_max_n": float(np.max(st_after["tactile_10"])),
                    },
                }
                hud = (
                    f"Chunk {chunk_idx+1}/{num_chunks} | VLA={vla_ms:.0f}ms | "
                    f"SONIC={step_info['sonic_ms']:.2f}ms | {args_cli.instruction}"
                )
                frame = _compose_4view(snap_obs, hud)
                vw.write(frame)

            obs = env.step_vla_chunk(
                actions_46,
                open_loop_sonic_ticks=ticks_this,
                chunk_fps=30.0,
                blend_frames=args_cli.blend_frames,
                render_every=2,  # 25 fps video from 50 Hz loop
                on_tick=_record_cb,
            )
            chunks_done += 1

            m = obs["metrics"]
            cs = obs["chunk_stats"]
            sonic_means_ms.append(cs["sonic_ms_mean"])
            min_up_z = min(min_up_z, m["up_z"])
            min_pelvis_z = min(min_pelvis_z, m["pelvis_pos"][2])
            max_bottle_lift = max(max_bottle_lift, m["bottle_lift_m"])
            min_bottle_plate_xy = min(min_bottle_plate_xy, m["bottle_to_plate_xy_m"])
            max_tactile_n = max(max_tactile_n, m["tactile_max_n"])
            fell = fell or cs["fallen"]

            if chunk_idx in (0, num_chunks // 2, num_chunks - 1) or fell:
                keyframes.append(
                    _compose_4view(
                        obs,
                        f"Chunk {chunk_idx+1}/{num_chunks} | VLA={vla_ms:.0f}ms | SONIC={cs['sonic_ms_mean']:.2f}ms",
                    )
                )

            print(
                f"  [Chunk {chunk_idx+1:2d}/{num_chunks}] t={m['sim_time_s']:5.2f}s | "
                f"VLA={vla_ms:6.1f}ms | SONIC={cs['sonic_ms_mean']:.2f}ms | "
                f"pelvis=({m['pelvis_pos'][0]:+.2f},{m['pelvis_pos'][1]:+.2f},{m['pelvis_pos'][2]:.3f}) up_z={m['up_z']:.3f} | "
                f"bottle_lift={m['bottle_lift_m']:+.3f}m d_plate={m['bottle_to_plate_xy_m']:.3f}m | "
                f"hand_mean=({np.mean(m['hand_norm_12'][:6]):.2f},{np.mean(m['hand_norm_12'][6:12]):.2f}) tac={m['tactile_max_n']:.2f}N"
            )
            if fell:
                print("  [WARN] Robot fell; stopping episode early.")
                break
    finally:
        vw.release()
        client.close()

    final_snap_path = os.path.join(args_cli.out_dir, f"{args_cli.exp_name}_final_4views.png")
    cv2.imwrite(final_snap_path, _compose_4view(obs, f"[FINAL] {args_cli.instruction}"))

    mimic_err = env.check_hand_mimic_error()
    report = {
        "exp_name": args_cli.exp_name,
        "policy_mode": args_cli.policy_mode,
        "scene_preset": args_cli.scene_preset,
        "sonic_policy_variant": args_cli.policy_variant,
        "sonic_resolved_root": env.wbc.resolved_deploy_root,
        "instruction": args_cli.instruction,
        "chunks_executed": chunks_done,
        "total_sonic_ticks": env.sonic_tick,
        "sim_duration_s": round(env.sonic_tick * env.control_dt, 3),
        "vla_latency_ms_mean": round(float(np.mean(vla_latencies_ms)), 2) if vla_latencies_ms else 0.0,
        "vla_latency_ms_steady": round(float(np.mean(vla_latencies_ms[1:])), 2) if len(vla_latencies_ms) > 1 else 0.0,
        "sonic_latency_ms_mean": round(float(np.mean(sonic_means_ms)), 3) if sonic_means_ms else 0.0,
        "min_up_z": round(min_up_z, 4),
        "min_pelvis_z_m": round(min_pelvis_z, 4),
        "fell": fell,
        "max_bottle_lift_m": round(max_bottle_lift, 4),
        "min_bottle_to_plate_xy_m": round(min_bottle_plate_xy, 4),
        "final_bottle_pos": [round(x, 4) for x in obs["metrics"]["bottle_pos"]],
        "max_tactile_force_n": round(max_tactile_n, 4),
        "hand_mimic_max_ratio_err": round(mimic_err, 4),
        "hand_expert_cmd_min": [round(float(x), 3) for x in hand_cmd_min],
        "hand_expert_cmd_max": [round(float(x), 3) for x in hand_cmd_max],
        "body_expert_cmd_range_rad": round(body_cmd_range, 4),
        "outputs": {
            "init_4views_png": init_snap_path,
            "final_4views_png": final_snap_path,
            "video_mp4": video_path,
        },
    }
    report_path = os.path.join(args_cli.out_dir, f"{args_cli.exp_name}_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n================ CLOSED-LOOP EVAL REPORT ================")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved report -> {report_path}")


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        rc = 1
    finally:
        simulation_app.close()
    sys.exit(rc)
