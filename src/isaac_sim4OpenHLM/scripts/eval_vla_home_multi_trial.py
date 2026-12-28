#!/usr/bin/env python3
"""Multi-Trial Closed-Loop VLA Evaluation in `humanoid_scene/home` (Small Bottle -> Large Tray)
with 50 Hz SONIC (`sonic_release`, pure stream_mode) + BrainCo Revo2 Direct Hand Driver.

Evaluates 10 diverse initial conditions (1 canonical + 9 wide-distribution LHS poses) using
the exact 2-condition Quality Gate (`not_fallen` & `bottle_in_plate` inside the 28x34cm tray),
saves smooth 25 fps H.264 4-view MP4 videos per trial, and writes a single `summary.json`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="10-trial closed-loop VLA eval in humanoid_scene/home")
parser.add_argument("--host", type=str, default="127.0.0.1")
parser.add_argument("--port", type=int, default=8015)
parser.add_argument("--num_trials", type=int, default=10)
parser.add_argument("--trial_indices", type=str, default="", help="Optional comma-separated trial indices to run (e.g. 1,3,4) within num_trials LHS slots")
parser.add_argument("--seed", type=int, default=9001, help="Held-out eval seed distinct from collection seed 2026")
parser.add_argument(
    "--instruction",
    type=str,
    default="Pick up the bottle on the table and place it on the tray.",
)
parser.add_argument("--max_sonic_ticks", type=int, default=1100, help="Max 50 Hz ticks per trial (1100 = 22.0 s)")
parser.add_argument("--open_loop_sonic_ticks", type=int, default=25, help="25 ticks @ 50Hz = 15 frames @ 30Hz")
parser.add_argument("--settle_ticks", type=int, default=45)
parser.add_argument("--blend_frames", type=int, default=5)
parser.add_argument("--video_stride", type=int, default=2, help="Record 1 frame every N 50Hz ticks (2 -> 25.0 fps real-time)")
parser.add_argument("--exp_name", type=str, default="eval_s3_sim_home_10trials")
parser.add_argument("--residual_ckpt", type=str, default="", help="Optional Stage-2 18-D tactile residual PPO checkpoint (.pt)")
parser.add_argument("--ablate_zero_rlt", action="store_true", default=False, help="Force e_rl=0 during residual inference (ablation)")
parser.add_argument("--policy_stride_ticks", type=int, default=5, help="Residual policy tick stride over 50 Hz sensor window")
parser.add_argument("--contact_challenge", action="store_true", default=False, help="Enable deterministic low-friction/mass + crush-limit challenge")
parser.add_argument("--friction_min", type=float, default=0.42)
parser.add_argument("--friction_max", type=float, default=0.85)
parser.add_argument("--mass_min", type=float, default=0.12)
parser.add_argument("--mass_max", type=float, default=0.34)
parser.add_argument("--crush_force_limit_n", type=float, default=52.0, help="Crush force violation threshold (N) when --contact_challenge is set")
parser.add_argument(
    "--out_dir",
    type=str,
    default=str(SRC_ROOT / "isaac_sim4OpenHLM/outputs/eval_s3_sim_home_10trials"),
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2
import numpy as np
import torch

from isaac_sim4OpenHLM.controllers.tactile_residual_ppo import (
    WRIST_HW_IDX_6,
    TactileSensorWindow28D,
    load_residual_policy_checkpoint,
)

from isaac_sim4OpenHLM.clients.openpi_ws_client import (
    OpenPIWebsocketClient,
    resize_with_pad_rgb,
)
from isaac_sim4OpenHLM.envs.g1_table_shelf_env import (
    G1TableShelfEvalCfg,
    G1TableShelfEvalEnv,
)
from isaac_sim4OpenHLM.experts.bottle_to_plate_expert import (
    BOTTLE_CENTER_LOCAL_Z,
    StratifiedHomeResetSampler,
    compute_bottle_point_world,
    evaluate_episode_quality_gate,
)


# Exact SONIC planner upright IDLE standing pose in MuJoCo/HW 29-joint order
# (left_leg[6], right_leg[6], waist[3], left_arm[7], right_arm[7]); matches training state[0].
SONIC_PLANNER_IDLE_HW_29 = np.array([
    -0.060, -0.006, -0.020,  0.240, -0.189,  0.005,
    -0.038, -0.006, -0.020,  0.210, -0.180,  0.005,
     0.016,  0.006,  0.003,
     0.005,  0.255, -0.450,  1.067, -0.183, -0.061,  0.035,
     0.007, -0.250,  0.485,  1.048,  0.102, -0.041, -0.095,
], dtype=np.float64)


def _compose_4view(obs: dict[str, Any], hud: str) -> np.ndarray:
    """Layout (960 x 996, H.264-even):
      Top row (3 x 320x240): [Right Wrist] | [Head Cam] | [Left Wrist]
      Main view (960x720)  : [        3rd Person (Largest)          ]
      Bottom bar (960x34)  : Episode telemetry HUD
    """
    top_w, top_h = 320, 240
    main_w, main_h = 960, 720

    def _overlay_header(bgr: np.ndarray, title: str, sub: str, bar_h: int = 34, title_scale: float = 0.46, sub_scale: float = 0.38) -> np.ndarray:
        overlay = bgr.copy()
        cv2.rectangle(overlay, (0, 0), (bgr.shape[1], bar_h), (12, 12, 16), -1)
        cv2.addWeighted(overlay, 0.68, bgr, 0.32, 0.0, bgr)
        cv2.putText(bgr, title, (7, 14), cv2.FONT_HERSHEY_SIMPLEX, title_scale, (0, 235, 255), 1, cv2.LINE_AA)
        cv2.putText(bgr, sub, (7, bar_h - 6), cv2.FONT_HERSHEY_SIMPLEX, sub_scale, (225, 255, 225), 1, cv2.LINE_AA)
        return bgr

    def _small_tile(rgb: np.ndarray, title: str, sub: str) -> np.ndarray:
        bgr = cv2.cvtColor(cv2.resize(rgb, (top_w, top_h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        return _overlay_header(bgr, title, sub, bar_h=34, title_scale=0.45, sub_scale=0.36)

    m = obs["metrics"]
    h12 = m["hand_norm_12"]
    # Top row left -> middle -> right: Right Wrist, Head Cam, Left Wrist
    t_rw = _small_tile(obs["right_wrist_image"], "Right Wrist", f"R_hand={np.mean(h12[6:12]):.2f} lift={m['bottle_lift_m']:+.3f}m")
    t_h = _small_tile(obs["head_image_left"], "Head Cam", f"t={m['sim_time_s']:.1f}s up_z={m['up_z']:.3f}")
    t_lw = _small_tile(obs["left_wrist_image"], "Left Wrist", f"L_hand={np.mean(h12[:6]):.2f} tac={m['tactile_max_n']:.1f}N")

    top_row = np.hstack([t_rw, t_h, t_lw])  # 960 x 240
    # Crisp 2px vertical separators between the 3 top cameras
    top_row[:, top_w - 1 : top_w + 1] = (40, 40, 46)
    top_row[:, 2 * top_w - 1 : 2 * top_w + 1] = (40, 40, 46)

    # Main 3rd-person view (960 x 720) with compact translucent top-left badge
    main_3p = cv2.cvtColor(cv2.resize(obs["third_person_image"], (main_w, main_h), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR)
    badge = main_3p.copy()
    cv2.rectangle(badge, (10, 10), (310, 42), (12, 12, 16), -1)
    cv2.addWeighted(badge, 0.65, main_3p, 0.35, 0.0, main_3p)
    cv2.putText(
        main_3p,
        f"3rd Person  |  d_tray={m['bottle_to_plate_xy_m']:.3f}m",
        (18, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (0, 235, 255),
        1,
        cv2.LINE_AA,
    )

    h_sep = np.full((2, main_w, 3), 40, dtype=np.uint8)
    bar = np.full((34, main_w, 3), (14, 14, 18), dtype=np.uint8)
    cv2.putText(bar, hud[:125], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([top_row, h_sep, main_3p, bar])


def _write_h264(frames: list[np.ndarray], out_mp4: Path, fps: float = 25.0) -> None:
    if not frames:
        return
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_mp4.with_suffix(".raw.mp4")
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    cmd = [
        "ffmpeg", "-y", "-i", str(tmp),
        "-c:v", "libx264", "-preset", "fast", "-crf", "24", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode == 0 and out_mp4.exists():
        tmp.unlink(missing_ok=True)
    else:
        tmp.rename(out_mp4)


def main() -> int:
    out_dir = Path(args_cli.out_dir)
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = G1TableShelfEvalCfg(
        scene_preset="tabletop_reach",
        policy_variant="release",
        use_gpu_sonic=True,
        load_planner=False,
        randomize_objects=False,
        seed=args_cli.seed,
        device=args_cli.device,
    )
    env = G1TableShelfEvalEnv(env_cfg)
    client = OpenPIWebsocketClient(host=args_cli.host, port=args_cli.port, timeout_s=180.0, retries=60)
    sampler = StratifiedHomeResetSampler(num_episodes=args_cli.num_trials, seed=args_cli.seed)
    res_policy = None
    tac_window = None
    if args_cli.residual_ckpt:
        res_policy, tac_norm, _ = load_residual_policy_checkpoint(
            args_cli.residual_ckpt,
            device=args_cli.device,
            override_ablate_zero_rlt=True if args_cli.ablate_zero_rlt else None,
        )
        tac_window = TactileSensorWindow28D(tac_norm, window_len=16)
        print(f"=== Loaded Stage-2 18D Tactile Residual Policy: {args_cli.residual_ckpt} (ablate_zero_rlt={res_policy.ablate_zero_rlt}) ===", flush=True)

    summary_path = out_dir / "summary.json"
    cached_by_idx: dict[int, dict[str, Any]] = {}
    if summary_path.exists():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            for item in prev.get("trials", []):
                if isinstance(item, dict) and "trial" in item and Path(item.get("video", "")).exists():
                    cached_by_idx[int(item["trial"])] = item
        except Exception:
            cached_by_idx = {}

    if args_cli.trial_indices.strip():
        target_indices = [int(x.strip()) for x in args_cli.trial_indices.split(",") if x.strip()]
    else:
        target_indices = list(range(args_cli.num_trials))

    results_by_idx: dict[int, dict[str, Any]] = dict(cached_by_idx)

    def _save_summary() -> dict[str, Any]:
        ordered = [results_by_idx[k] for k in sorted(results_by_idx.keys())]
        p_cnt = sum(1 for r in ordered if r["gate"]["passed"])
        n_done = len(ordered)
        summary_obj = {
            "exp_name": args_cli.exp_name,
            "instruction": args_cli.instruction,
            "seed": args_cli.seed,
            "num_trials": args_cli.num_trials,
            "completed_trials": n_done,
            "video_fps": round(50.0 / float(max(1, int(args_cli.video_stride))), 2),
            "passed_count": p_cnt,
            "success_rate": round(p_cnt / max(1, n_done), 4),
            "not_fallen_count": sum(1 for r in ordered if r["gate"]["not_fallen"]),
            "lifted_count": sum(1 for r in ordered if r["max_bottle_lift_m"] >= 0.04),
            "contact_challenge": bool(args_cli.contact_challenge),
            "crush_force_limit_n": float(args_cli.crush_force_limit_n) if args_cli.contact_challenge else 0.0,
            "residual_ckpt": args_cli.residual_ckpt,
            "ablate_zero_rlt": bool(res_policy.ablate_zero_rlt) if res_policy is not None else False,
            "clean_no_crush_passed_count": sum(1 for r in ordered if r.get("clean_no_crush_passed", r["gate"]["passed"])),
            "clean_no_crush_success_rate": round(sum(1 for r in ordered if r.get("clean_no_crush_passed", r["gate"]["passed"])) / max(1, n_done), 4),
            "crush_violated_count": sum(1 for r in ordered if r.get("crush_violated", False)),
            "dropped_after_lift_count": sum(1 for r in ordered if r.get("dropped_after_lift", False)),
            "mean_max_lift_m": round(float(np.mean([r["max_bottle_lift_m"] for r in ordered])), 4) if ordered else 0.0,
            "mean_max_tactile_n": round(float(np.mean([r.get("max_tactile_n", 0.0) for r in ordered])), 2) if ordered else 0.0,
            "trials": ordered,
        }
        tmp_sum = summary_path.with_suffix(".tmp.json")
        tmp_sum.write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_sum, summary_path)
        return summary_obj

    passed_cnt = sum(1 for r in results_by_idx.values() if r["gate"]["passed"])

    try:
        for t_idx in target_indices:
            smp = sampler.get_slot_sample(t_idx, retry_idx=0)
            if t_idx in results_by_idx:
                rec = results_by_idx[t_idx]
                print(f"  [Trial {t_idx:02d}] Resumed cached result: passed={rec['gate']['passed']}", flush=True)
                continue
            # Optional deterministic Contact-Challenge physics perturbation (same seed+trial across all 3 methods!)
            if args_cli.contact_challenge:
                rng_tr = np.random.default_rng(int(args_cli.seed) * 1000 + int(t_idx))
                b_fric = float(rng_tr.uniform(args_cli.friction_min, args_cli.friction_max))
                b_mass = float(rng_tr.uniform(args_cli.mass_min, args_cli.mass_max))
                crush_limit = float(args_cli.crush_force_limit_n)
            else:
                b_fric = None
                b_mass = None
                crush_limit = 0.0
            phys_info = env.set_bottle_physics_challenge(friction=b_fric, mass_kg=b_mass)
            # Reset scene & settle into upright SONIC IDLE pose matching training distribution
            env.reset(settle_ticks=1, reset_overrides=smp.to_reset_overrides())
            hold_body = np.tile(SONIC_PLANNER_IDLE_HW_29.reshape(1, 29), (max(55, args_cli.settle_ticks + 5), 1))
            hold_root = np.zeros((hold_body.shape[0], 3), dtype=np.float64)
            env.wbc.set_body_chunk_32(hold_body, hold_root, chunk_fps=50.0, blend_frames=0)
            for _ in range(args_cli.settle_ticks):
                st_s = env._read_raw_state()
                wbc_s = env.wbc.step(st_s["root_quat_wxyz"], st_s["root_ang_vel_b"], st_s["body_q_hw"], st_s["body_dq_hw"])
                lh_s, rh_s, _ = env.hand_driver.step_50hz()
                env._apply_targets_and_step_physics(wbc_s["body_q_target_hw_29"], lh_s, rh_s, render=False)
            env.sim.render()
            env.scene.update(env.cfg.physics_dt)
            env.sonic_tick = 0
            env._last_obs_tick = 0
            if tac_window is not None:
                st0_tac = env._read_raw_state()
                tac_window.reset(st0_tac["tactile_10"], st0_tac["hand_norm_12"], st0_tac["body_q_hw"][list(WRIST_HW_IDX_6)])
            obs = env.get_vla_observation(include_third_person=True)
            video_stride = max(1, int(args_cli.video_stride))
            video_fps = 50.0 / float(video_stride)
            frames: list[np.ndarray] = []
            # Capture exact t=0.0s initial frame
            frames.append(_compose_4view(obs, f"Trial {t_idx} ({smp.label}) | Chunk 0 | t=0.0s | {video_fps:.1f}fps"))
            fell = False
            any_fallen = False
            max_lift = 0.0
            max_tactile_n = 0.0
            crush_violated = False
            lifted_ever = False
            dropped_after_lift = False
            hand_delta_list: list[float] = []
            wrist_delta_list: list[float] = []
            min_up_z = obs["metrics"]["up_z"]
            vla_ms_list: list[float] = []
            in_tray_hold_chunks = 0

            num_chunks = max(1, (args_cli.max_sonic_ticks + args_cli.open_loop_sonic_ticks - 1) // args_cli.open_loop_sonic_ticks)
            t0_ep = time.perf_counter()

            for c_idx in range(num_chunks):
                req = {
                    "observation/head_image_left": resize_with_pad_rgb(obs["head_image_left"], 224, 224),
                    "observation/left_wrist_image": resize_with_pad_rgb(obs["left_wrist_image"], 224, 224),
                    "observation/right_wrist_image": resize_with_pad_rgb(obs["right_wrist_image"], 224, 224),
                    "observation/state": obs["state"].astype(np.float32),
                    "prompt": args_cli.instruction,
                }
                tv0 = time.perf_counter()
                resp = client.infer(req)
                vla_ms = (time.perf_counter() - tv0) * 1000.0
                vla_ms_list.append(vla_ms)

                actions_46 = np.asarray(resp["actions"], dtype=np.float32)
                e_rl_np = np.asarray(resp.get("rl_token", np.zeros(64, dtype=np.float32)), dtype=np.float32).reshape(64)
                ticks_this = min(args_cli.open_loop_sonic_ticks, args_cli.max_sonic_ticks - c_idx * args_cli.open_loop_sonic_ticks)

                def _cb(tick_id: int, st_after: dict[str, Any], info: dict[str, Any]) -> None:
                    nonlocal any_fallen, max_tactile_n, crush_violated, lifted_ever, dropped_after_lift
                    if info["fallen"]:
                        any_fallen = True
                    tac_m = float(np.max(st_after["tactile_10"]))
                    max_tactile_n = max(max_tactile_n, tac_m)
                    if crush_limit > 0.0 and tac_m > crush_limit:
                        crush_violated = True
                    lift_now = float(st_after["bottle_pos"][2] - env._bottle_init_pos[2])
                    if lift_now >= 0.06:
                        lifted_ever = True
                    p_bc = compute_bottle_point_world(st_after["bottle_pos"], st_after["bottle_quat_xyzw"], BOTTLE_CENTER_LOCAL_Z)
                    d_plate = float(np.linalg.norm(p_bc[:2] - st_after["plate_pos"][:2]))
                    if lifted_ever and lift_now < 0.025 and d_plate > 0.14:
                        dropped_after_lift = True
                    if tick_id % video_stride == 0:
                        snap = {
                            "head_image_left": env._read_camera_rgb("head_camera"),
                            "left_wrist_image": env._read_camera_rgb("left_wrist_camera"),
                            "right_wrist_image": env._read_camera_rgb("right_wrist_camera"),
                            "third_person_image": env._read_camera_rgb("third_person_camera"),
                            "metrics": {
                                "sim_time_s": tick_id * env.control_dt,
                                "up_z": st_after["up_z"],
                                "bottle_lift_m": lift_now,
                                "bottle_to_plate_xy_m": d_plate,
                                "hand_norm_12": st_after["hand_norm_12"].tolist(),
                                "tactile_max_n": tac_m,
                            },
                        }
                        dh = info.get("hand_delta_l2", 0.0)
                        dw = info.get("wrist_delta_l2", 0.0)
                        extra_hud = f" | dH={dh:.2f} dW={dw:.2f}" if res_policy is not None else ""
                        chal_hud = f" | mu={phys_info['friction']:.2f} m={phys_info['mass_kg']:.2f}kg" if args_cli.contact_challenge else ""
                        hud = f"T{t_idx} ({smp.label}) | t={tick_id * env.control_dt:.1f}s | F={tac_m:4.1f}N{extra_hud}{chal_hud}"
                        frames.append(_compose_4view(snap, hud))

                if res_policy is not None and tac_window is not None:
                    def _eval_pol_fn(tac_win_np: np.ndarray, a_ref_18: np.ndarray, _st_b: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
                        with torch.no_grad():
                            a_t, _, _, _, _ = res_policy.act(
                                torch.from_numpy(e_rl_np)[None].to(args_cli.device),
                                torch.from_numpy(tac_win_np)[None].to(args_cli.device),
                                torch.from_numpy(a_ref_18)[None].to(args_cli.device),
                                deterministic=True,
                                apply_ref_dropout=False,
                            )
                        a_np = a_t[0].cpu().numpy().astype(np.float32)
                        hand_delta_list.append(float(np.linalg.norm(a_np[:12] - a_ref_18[:12])))
                        wrist_delta_list.append(float(np.linalg.norm(a_np[12:] - a_ref_18[12:])))
                        return a_np, {}

                    obs, ch_info = env.step_vla_chunk_with_tactile_policy(
                        actions_46,
                        tac_window=tac_window,
                        policy_fn=_eval_pol_fn,
                        open_loop_sonic_ticks=ticks_this,
                        policy_stride_ticks=args_cli.policy_stride_ticks,
                        chunk_fps=30.0,
                        blend_frames=args_cli.blend_frames,
                        crush_force_limit_n=0.0,  # record crush_violated without aborting video mid-eval
                        render_every=video_stride,
                        include_third_person=True,
                        on_tick=_cb,
                    )
                    max_tactile_n = max(max_tactile_n, float(ch_info["max_tactile_n"]))
                    if crush_limit > 0.0 and float(ch_info["max_tactile_n"]) > crush_limit:
                        crush_violated = True
                else:
                    obs = env.step_vla_chunk(
                        actions_46,
                        open_loop_sonic_ticks=ticks_this,
                        chunk_fps=30.0,
                        blend_frames=args_cli.blend_frames,
                        render_every=video_stride,
                        on_tick=_cb,
                    )
                m = obs["metrics"]
                max_lift = max(max_lift, float(m["bottle_lift_m"]))
                min_up_z = min(min_up_z, float(m["up_z"]))
                if obs["chunk_stats"]["fallen"]:
                    fell = True
                    any_fallen = True
                    break

                # Check if bottle already released and resting cleanly inside the large tray
                raw_now = env._read_raw_state()
                g_now = evaluate_episode_quality_gate(raw_now, any_tick_fallen=any_fallen)
                r_hand_open = float(np.mean(raw_now["hand_norm_12"][6:12])) < 0.45
                if g_now["passed"] and r_hand_open:
                    in_tray_hold_chunks += 1
                    if in_tray_hold_chunks >= 3:
                        break
                else:
                    in_tray_hold_chunks = 0

            final_raw = env._read_raw_state()
            gate = evaluate_episode_quality_gate(final_raw, any_tick_fallen=any_fallen)
            if gate["passed"]:
                passed_cnt += 1

            vid_path = vid_dir / f"trial_{t_idx:02d}_{smp.label}.mp4"
            _write_h264(frames, vid_path, fps=video_fps)

            tag = "PASS" if gate["passed"] else "FAIL"
            rec = {
                "trial": t_idx,
                "label": smp.label,
                "sample": smp.to_dict(),
                "gate": gate,
                "max_bottle_lift_m": round(max_lift, 4),
                "max_tactile_n": round(max_tactile_n, 2),
                "crush_violated": bool(crush_violated),
                "clean_no_crush_passed": bool(gate["passed"] and (not crush_violated)),
                "dropped_after_lift": bool(dropped_after_lift),
                "bottle_friction": phys_info["friction"],
                "bottle_mass_kg": phys_info["mass_kg"],
                "mean_hand_delta_l2": round(float(np.mean(hand_delta_list)), 4) if hand_delta_list else 0.0,
                "mean_wrist_delta_l2": round(float(np.mean(wrist_delta_list)), 4) if wrist_delta_list else 0.0,
                "min_up_z": round(min_up_z, 4),
                "sim_duration_s": round(env.sonic_tick * env.control_dt, 2),
                "vla_ms_mean": round(float(np.mean(vla_ms_list)), 1) if vla_ms_list else 0.0,
                "wall_s": round(time.perf_counter() - t0_ep, 1),
                "video": str(vid_path),
            }
            results_by_idx[t_idx] = rec
            _save_summary()
            print(
                f"  [Trial {t_idx:02d}/{args_cli.num_trials} {smp.label:12s}] {tag} "
                f"(not_fallen={gate['not_fallen']}, in_tray={gate['bottle_in_plate']}, "
                f"d_tray={gate['final_center_to_plate_xy_m']:.3f}m, max_lift={max_lift:+.3f}m, "
                f"t={rec['sim_duration_s']:.1f}s, vla={rec['vla_ms_mean']:.0f}ms)",
                flush=True,
            )
    finally:
        client.close()

    summary = _save_summary()
    n_done = summary["completed_trials"]
    print(
        f"\n=== [EVAL DONE] {summary['passed_count']}/{n_done} PASSED "
        f"({100.0 * summary['success_rate']:.1f}%), lifted={summary['lifted_count']}/{n_done}, "
        f"not_fallen={summary['not_fallen_count']}/{n_done} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    rc = 0
    try:
        rc = main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        rc = 1
    finally:
        try:
            simulation_app.close()
        except Exception:
            pass
    sys.exit(rc)
