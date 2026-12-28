#!/usr/bin/env python3
"""Collect & Verify 50 Wide-Distribution Whole-Body Expert Demonstrations in `humanoid_scene/home`
for Dual-Action-Expert VLA (46-D Body 34D + Hand 12D) + 50 Hz SONIC + BrainCo Revo2.

Modes:
  --mode verify_expert : Step 1 verification (Gate 0A: 7-corner wide-distribution stress test
                         + Gate 0B: 30 Hz open-loop `step_vla_chunk` replay verification).
  --mode collect       : Step 2 automated wide-distribution 9-DoF LHS collection (default 50 eps)
                         filtered by the minimal 2-condition Quality Gate (`not_fallen` & `bottle_in_plate`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any

import cv2
import numpy as np
from PIL import Image

# Ensure repo src paths are importable
REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect wide-distribution G1 home bottle-to-plate expert demos")
    parser.add_argument("--mode", choices=["verify_expert", "collect"], default="verify_expert")
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--max-retries-per-slot", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--prompt",
        type=str,
        default="Pick up the bottle on the table and place it on the tray.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(SRC_ROOT / "isaac_sim4OpenHLM/outputs/sim_home_demos_50"),
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--save-all-videos", action="store_true", default=False)
    parser.add_argument("--corners", type=str, default="", help="Optional comma-separated corner indices for verify_expert")
    parser.add_argument("--slot-start", type=int, default=0, help="Inclusive start episode slot for sharded collection")
    parser.add_argument("--slot-end", type=int, default=-1, help="Exclusive end episode slot (-1 = num_episodes)")
    return parser.parse_args()


args_cli = parse_args()

# Launch Isaac Sim AppLauncher BEFORE importing Isaac Lab modules
from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=args_cli.headless, enable_cameras=True)
simulation_app = app_launcher.app

from isaac_sim4OpenHLM.config.g1_edu_u8_revo2_cfg import REVO2_UPPER_LIMITS_RAD, SONIC_DEFAULT_ANGLES_29
from isaac_sim4OpenHLM.envs.g1_table_shelf_env import (
    G1TableShelfEvalCfg,
    G1TableShelfEvalEnv,
    pack_dual46_state,
)
from isaac_sim4OpenHLM.experts.bottle_to_plate_expert import (
    BOTTLE_CENTER_LOCAL_Z,
    PLATE_ACCEPT_RADIUS_M,
    PLATE_OUTER_RADIUS_M,
    BottleToPlateExpert,
    EpisodeResetSample,
    StratifiedHomeResetSampler,
    compute_bottle_point_world,
    evaluate_episode_quality_gate,
)

MASK_WBT_46 = np.ones((46,), dtype=np.float32)


def resize_with_pad_rgb(img: np.ndarray, width: int = 224, height: int = 224) -> np.ndarray:
    """Exact OpenPI letterbox resize-with-pad matching `eval_vla_sonic_closedloop.py`."""
    pil_img = Image.fromarray(np.asarray(img, dtype=np.uint8))
    cur_w, cur_h = pil_img.size
    if cur_w == width and cur_h == height:
        return np.asarray(pil_img, dtype=np.uint8)
    ratio = max(cur_w / width, cur_h / height)
    new_w = max(1, int(cur_w / ratio))
    new_h = max(1, int(cur_h / ratio))
    resized = pil_img.resize((new_w, new_h), resample=Image.BILINEAR)
    out = Image.new("RGB", (width, height), (0, 0, 0))
    pad_w = (width - new_w) // 2
    pad_h = (height - new_h) // 2
    out.paste(resized, (pad_w, pad_h))
    return np.asarray(out, dtype=np.uint8)


def compose_4view_frame(
    head_rgb: np.ndarray,
    lw_rgb: np.ndarray,
    rw_rgb: np.ndarray,
    tp_rgb: np.ndarray,
    overlay_text: str,
) -> np.ndarray:
    """Build 960x720 BGR 2x2 grid for inspection MP4s."""
    w, h = 480, 360
    panels = []
    for img, lbl in [
        (head_rgb, "Head Cam"),
        (tp_rgb, "3rd Person"),
        (lw_rgb, "Left Wrist"),
        (rw_rgb, "Right Wrist"),
    ]:
        bgr = cv2.cvtColor(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr, (0, 0), (165, 24), (0, 0, 0), -1)
        cv2.putText(bgr, lbl, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        panels.append(bgr)
    grid = np.vstack([np.hstack([panels[0], panels[1]]), np.hstack([panels[2], panels[3]])])
    cv2.rectangle(grid, (0, grid.shape[0] - 32), (grid.shape[1], grid.shape[0]), (0, 0, 0), -1)
    cv2.putText(
        grid,
        overlay_text,
        (10, grid.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 255, 240),
        1,
        cv2.LINE_AA,
    )
    return grid


def write_h264_mp4(frames_bgr: list[np.ndarray], out_path: Path, fps: float = 15.0) -> None:
    if not frames_bgr:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".raw.mp4")
    h, w = frames_bgr[0].shape[:2]
    writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in frames_bgr:
        writer.write(fr)
    writer.release()
    # Re-encode to browser/player-compatible H.264 if ffmpeg is available
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(tmp_path),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "23",
                str(out_path),
            ],
            check=True,
        )
        tmp_path.unlink(missing_ok=True)
    except Exception:
        tmp_path.rename(out_path)


def run_expert_episode(
    env: G1TableShelfEvalEnv,
    expert: BottleToPlateExpert,
    sample: EpisodeResetSample,
    *,
    record_video: bool = False,
    video_stride_30hz: int = 2,
    max_ticks_50hz: int = 1200,
) -> dict[str, Any]:
    """Run one 50 Hz closed-loop expert episode and capture aligned 30 Hz observation/action sequences."""
    # Ensure planner mode is active (not stream_mode)
    env.wbc.stream_mode = False
    ov = sample.to_reset_overrides()
    env.reset(settle_ticks=40, reset_overrides=ov)
    raw0 = env._read_raw_state()
    expert.reset(sample, raw0)

    # Pre-compute which 50 Hz ticks correspond to 30 Hz frames: k_m = round(m * 50 / 30)
    # 50 Hz ticks: 0, 2, 3, 5, 7, 8, 10, ... (exactly 30 frames per 50 ticks = 30.0 Hz)
    sample_30_ticks: dict[int, int] = {}
    for m in range(int(max_ticks_50hz * 30 / 50) + 5):
        k = int(round(m * 50.0 / 30.0))
        if k not in sample_30_ticks:
            sample_30_ticks[k] = m

    head_frames_30: list[np.ndarray] = []
    lw_frames_30: list[np.ndarray] = []
    rw_frames_30: list[np.ndarray] = []
    states_30: list[np.ndarray] = []
    actions_30: list[np.ndarray] = []
    tactile_30: list[np.ndarray] = []
    video_frames: list[np.ndarray] = []

    prev_yaw = float(raw0["yaw"])
    any_fallen = False
    min_up_z = float(raw0["up_z"])
    max_bottle_lift = 0.0
    pelvis_start_xy = raw0["root_pos"][:2].copy()
    pelvis_post_walk_xy = pelvis_start_xy.copy()
    walk_done_recorded = False
    stage_transitions: list[tuple[int, str]] = [(0, expert.stage)]
    last_stage = expert.stage

    t0_wall = time.perf_counter()
    ticks_executed = 0

    for tick in range(max_ticks_50hz):
        raw = env._read_raw_state()
        if raw["up_z"] < 0.55 or raw["root_pos"][2] < 0.45:
            any_fallen = True
        min_up_z = min(min_up_z, float(raw["up_z"]))
        max_bottle_lift = max(max_bottle_lift, float(raw["bottle_pos"][2] - env._bottle_init_pos[2]))

        # Compute instantaneous yaw velocity for 46-D state (matches env.get_vla_observation)
        if tick == 0:
            yaw_vel = 0.0
        else:
            dyaw = math.atan2(math.sin(raw["yaw"] - prev_yaw), math.cos(raw["yaw"] - prev_yaw))
            yaw_vel = float(dyaw / env.control_dt)
        prev_yaw = float(raw["yaw"])

        is_sample_tick = tick in sample_30_ticks
        if is_sample_tick:
            # Capture synchronized camera frames BEFORE stepping physics with this tick's action
            head_raw = env._read_camera_rgb("head_camera")
            lw_raw = env._read_camera_rgb("left_wrist_camera")
            rw_raw = env._read_camera_rgb("right_wrist_camera")
            head_frames_30.append(resize_with_pad_rgb(head_raw, 224, 224))
            lw_frames_30.append(resize_with_pad_rgb(lw_raw, 224, 224))
            rw_frames_30.append(resize_with_pad_rgb(rw_raw, 224, 224))

            root_meas_3 = np.array([raw["roll"], raw["pitch"], yaw_vel], dtype=np.float32)
            state_46 = pack_dual46_state(raw["body_q_hw"], raw["hand_norm_12"], root_meas_3)
            states_30.append(state_46)
            tactile_30.append(np.asarray(raw["tactile_10"], dtype=np.float32).copy())

            if record_video and (len(states_30) - 1) % max(1, video_stride_30hz) == 0:
                tp_raw = env._read_camera_rgb("third_person_camera")
                p_bc = compute_bottle_point_world(raw["bottle_pos"], raw["bottle_quat_xyzw"], BOTTLE_CENTER_LOCAL_Z)
                d_bp = float(np.linalg.norm(p_bc[:2] - raw["plate_pos"][:2]))
                ov = (
                    f"[{sample.label}] t={tick * 0.02:4.1f}s | {expert.stage:15s} | "
                    f"pelvis=({raw['root_pos'][0]:+.2f},{raw['root_pos'][1]:+.2f}) yaw={math.degrees(raw['yaw']):+4.1f}deg | "
                    f"d_plate={d_bp:.3f}m"
                )
                video_frames.append(compose_4view_frame(head_raw, lw_raw, rw_raw, tp_raw, ov))

        # Expert step updates SONIC commands & returns 12D Stark normalized hand targets
        cmd_hand_norm_12, done = expert.step(raw)
        if expert.stage != last_stage:
            stage_transitions.append((tick, expert.stage))
            if last_stage == "WALK_UP" and not walk_done_recorded:
                pelvis_post_walk_xy = raw["root_pos"][:2].copy()
                walk_done_recorded = True
            last_stage = expert.stage

        # Execute 50 Hz SONIC step -> snapshot EXACT reference consumed by sonic_release Encoder
        wbc_out = env.wbc.step(
            raw["root_quat_wxyz"],
            raw["root_ang_vel_b"],
            raw["body_q_hw"],
            raw["body_dq_hw"],
        )

        # Record zero-lag 46D action label on sampled 30 Hz ticks
        if is_sample_tick:
            action_46 = pack_dual46_state(
                wbc_out["ref_body_q_hw_29"],
                cmd_hand_norm_12,
                wbc_out["ref_root_rpy_vel_3"],
            )
            actions_30.append(action_46)

        # Apply strict two-branch physical control (SONIC body PD + Revo2 direct fingers)
        lh_rad_6 = np.clip(cmd_hand_norm_12[:6], 0.0, 1.0) * REVO2_UPPER_LIMITS_RAD
        rh_rad_6 = np.clip(cmd_hand_norm_12[6:12], 0.0, 1.0) * REVO2_UPPER_LIMITS_RAD

        # Render only when NEXT tick will be sampled (plus final tick) to keep collection fast
        next_needs_render = ((tick + 1) in sample_30_ticks) or done or (tick == max_ticks_50hz - 1)
        env._apply_targets_and_step_physics(
            wbc_out["body_q_target_hw_29"],
            lh_rad_6,
            rh_rad_6,
            render=next_needs_render,
        )
        ticks_executed = tick + 1

        if done:
            break

    final_raw = env._read_raw_state()
    gate = evaluate_episode_quality_gate(final_raw, any_tick_fallen=any_fallen)
    wall_s = time.perf_counter() - t0_wall

    # Safety: ensure equal lengths
    n30 = min(len(head_frames_30), len(states_30), len(actions_30), len(tactile_30))
    return {
        "sample": sample,
        "gate": gate,
        "aborted_early": expert.aborted_early,
        "abort_reason": expert.abort_reason,
        "ticks_50hz": ticks_executed,
        "num_frames_30hz": n30,
        "sim_duration_s": round(ticks_executed * 0.02, 2),
        "wall_s": round(wall_s, 2),
        "min_up_z": round(min_up_z, 4),
        "max_bottle_lift_m": round(max_bottle_lift, 4),
        "walk_dx_m": round(float(pelvis_post_walk_xy[0] - pelvis_start_xy[0]), 4),
        "walk_dy_m": round(float(pelvis_post_walk_xy[1] - pelvis_start_xy[1]), 4),
        "pelvis_post_walk_xy": [round(float(x), 4) for x in pelvis_post_walk_xy],
        "anchor_xy": [round(float(x), 4) for x in expert.anchor_xy],
        "stage_transitions": stage_transitions,
        "head_image_left": np.stack(head_frames_30[:n30], axis=0) if n30 > 0 else np.zeros((0, 224, 224, 3), np.uint8),
        "left_wrist_image": np.stack(lw_frames_30[:n30], axis=0) if n30 > 0 else np.zeros((0, 224, 224, 3), np.uint8),
        "right_wrist_image": np.stack(rw_frames_30[:n30], axis=0) if n30 > 0 else np.zeros((0, 224, 224, 3), np.uint8),
        "state": np.stack(states_30[:n30], axis=0).astype(np.float32) if n30 > 0 else np.zeros((0, 46), np.float32),
        "actions": np.stack(actions_30[:n30], axis=0).astype(np.float32) if n30 > 0 else np.zeros((0, 46), np.float32),
        "tactile_10": np.stack(tactile_30[:n30], axis=0).astype(np.float32) if n30 > 0 else np.zeros((0, 10), np.float32),
        "tactile_max_n": round(float(np.max(tactile_30[:n30])) if n30 > 0 else 0.0, 4),
        "video_frames": video_frames,
    }


def run_open_loop_replay_verification(
    env: G1TableShelfEvalEnv,
    sample: EpisodeResetSample,
    actions_30hz: np.ndarray,
    *,
    open_loop_sonic_ticks: int = 25,
    chunk_horizon: int = 50,
    record_video: bool = True,
) -> dict[str, Any]:
    """Gate 0B: Replay recorded 30 Hz `actions_46` chunks strictly through `env.step_vla_chunk()`
    (pure SONIC stream_mode, identical to VLA inference!) to verify zero-lag controller parity."""
    # Force pure stream_mode (disabling planner replanning just like VLA inference)
    ov = sample.to_reset_overrides()
    env.reset(settle_ticks=40, reset_overrides=ov)
    hold_body = np.tile(SONIC_DEFAULT_ANGLES_29.reshape(1, 29), (55, 1))
    hold_root = np.zeros((55, 3), dtype=np.float64)
    env.wbc.set_body_chunk_32(hold_body, hold_root, chunk_fps=50.0, blend_frames=0)

    n_frames = actions_30hz.shape[0]
    print(f"    [Gate0B Replay] starting {sample.label} ({n_frames} frames @ 30Hz)...", flush=True)
    step_30 = int(round(open_loop_sonic_ticks * 30.0 / 50.0))  # 25 ticks @ 50Hz = 15 frames @ 30Hz
    video_frames: list[np.ndarray] = []
    any_fallen = False

    def _on_tick(sonic_tick: int, st_after: dict[str, Any], info: dict[str, Any]) -> None:
        nonlocal any_fallen
        if info["fallen"]:
            any_fallen = True
        if record_video and (sonic_tick % 4 == 0):
            h_img = env._read_camera_rgb("head_camera")
            lw_img = env._read_camera_rgb("left_wrist_camera")
            rw_img = env._read_camera_rgb("right_wrist_camera")
            tp_img = env._read_camera_rgb("third_person_camera")
            p_bc = compute_bottle_point_world(st_after["bottle_pos"], st_after["bottle_quat_xyzw"], BOTTLE_CENTER_LOCAL_Z)
            d_bp = float(np.linalg.norm(p_bc[:2] - st_after["plate_pos"][:2]))
            ov = (
                f"[REPLAY {sample.label}] t={sonic_tick * 0.02:4.1f}s | "
                f"pelvis=({st_after['root_pos'][0]:+.2f},{st_after['root_pos'][1]:+.2f}) | d_plate={d_bp:.3f}m"
            )
            video_frames.append(compose_4view_frame(h_img, lw_img, rw_img, tp_img, ov))

    idx = 0
    while idx < n_frames:
        chunk = actions_30hz[idx : idx + chunk_horizon]
        if chunk.shape[0] < chunk_horizon:
            pad = np.repeat(chunk[-1:], chunk_horizon - chunk.shape[0], axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
        ticks_this = min(open_loop_sonic_ticks, max(1, int(round((n_frames - idx) * 50.0 / 30.0))))
        obs = env.step_vla_chunk(
            chunk,
            open_loop_sonic_ticks=ticks_this,
            chunk_fps=30.0,
            blend_frames=5,
            render_every=4 if record_video else 0,
            on_tick=_on_tick,
        )
        if obs["chunk_stats"]["fallen"]:
            any_fallen = True
            break
        idx += step_30

    final_raw = env._read_raw_state()
    gate = evaluate_episode_quality_gate(final_raw, any_tick_fallen=any_fallen)
    return {
        "sample_label": sample.label,
        "gate": gate,
        "video_frames": video_frames,
    }


def save_episode_npz(ep_path: Path, ep_res: dict[str, Any], prompt: str, episode_idx: int) -> None:
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "episode_index": int(episode_idx),
        "prompt": prompt,
        "fps": 30,
        "sample": ep_res["sample"].to_dict(),
        "gate": ep_res["gate"],
        "sim_duration_s": ep_res["sim_duration_s"],
        "num_frames_30hz": ep_res["num_frames_30hz"],
        "walk_dx_m": ep_res["walk_dx_m"],
        "walk_dy_m": ep_res["walk_dy_m"],
        "pelvis_post_walk_xy": ep_res["pelvis_post_walk_xy"],
        "anchor_xy": ep_res["anchor_xy"],
    }
    tmp_path = ep_path.with_name(ep_path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp_path,
        head_image_left=ep_res["head_image_left"],
        left_wrist_image=ep_res["left_wrist_image"],
        right_wrist_image=ep_res["right_wrist_image"],
        state=ep_res["state"],
        actions=ep_res["actions"],
        tactile_10=ep_res["tactile_10"],
        action_loss_mask=MASK_WBT_46,
        prompt=np.array(prompt),
        metadata_json=np.array(json.dumps(meta, ensure_ascii=False)),
    )
    os.replace(tmp_path, ep_path)


def render_distribution_coverage_plot(records: list[dict[str, Any]], out_png: Path) -> None:
    """Render 2-panel visualization of 50-episode initial pose coverage & final plate placement accuracy."""
    canvas_w, canvas_h = 1400, 720
    img = np.full((canvas_h, canvas_w, 3), 250, dtype=np.uint8)

    # Panel 1 (left 760px): Bird's-eye world XY map (x in [-0.25, +0.90], y in [-0.48, +0.48])
    x_min, x_max = -0.24, 0.86
    y_min, y_max = -0.46, 0.46
    p1_x0, p1_y0, p1_w, p1_h = 60, 70, 660, 580

    def w2p1(wx: float, wy: float) -> tuple[int, int]:
        # World +X goes UP on map (robot at bottom facing up toward table), +Y goes LEFT (natural top-down robot view)
        u = int(round(p1_x0 + (0.5 - wy / (y_max - y_min)) * p1_w))
        v = int(round(p1_y0 + (1.0 - (wx - x_min) / (x_max - x_min)) * p1_h))
        return u, v

    cv2.rectangle(img, (p1_x0, p1_y0), (p1_x0 + p1_w, p1_y0 + p1_h), (210, 210, 210), 1)
    # Draw warm-oak tabletop region (x in [0.43, 0.86], y in [-0.46, +0.46])
    tl_t = w2p1(0.86, 0.45)
    br_t = w2p1(0.43, -0.45)
    cv2.rectangle(img, tl_t, br_t, (215, 232, 245), -1)
    cv2.rectangle(img, tl_t, br_t, (110, 145, 180), 2)
    cv2.putText(img, "Warm-Oak Tabletop (front edge x=0.43m)", (tl_t[0] + 10, tl_t[1] + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 95, 125), 1, cv2.LINE_AA)

    for r in records:
        smp = r["sample"]
        rx, ry, ryaw = smp["robot_xy_yaw"]
        bx, by, _ = smp["bottle_xy_yaw"]
        px, py, _ = smp["plate_xy_yaw"]

        # Plate initial circle (red/pink)
        pc = w2p1(px, py)
        cv2.circle(img, pc, 14, (190, 190, 245), 1, cv2.LINE_AA)
        cv2.circle(img, pc, 4, (50, 50, 220), -1, cv2.LINE_AA)

        # Bottle initial dot (blue)
        bc = w2p1(bx, by)
        cv2.circle(img, bc, 5, (210, 110, 20), -1, cv2.LINE_AA)

        # Transport line bottle -> plate
        cv2.line(img, bc, pc, (205, 205, 205), 1, cv2.LINE_AA)

        # Robot initial position + yaw arrow (green)
        rc = w2p1(rx, ry)
        rc_tip = w2p1(rx + 0.055 * math.cos(ryaw), ry + 0.055 * math.sin(ryaw))
        cv2.arrowedLine(img, rc, rc_tip, (35, 155, 55), 2, cv2.LINE_AA, tipLength=0.35)

        # Post-walk pelvis dot (purple)
        aw = w2p1(r["pelvis_post_walk_xy"][0], r["pelvis_post_walk_xy"][1])
        cv2.circle(img, aw, 3, (165, 60, 165), -1, cv2.LINE_AA)

    cv2.putText(img, f"Top-Down Distribution Coverage ({len(records)} Valid Episodes)", (p1_x0, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(img, "Green arrows: Robot init (x,y,yaw) | Purple: Post-walk | Blue: Bottle init | Red: Plate init",
                (p1_x0, p1_y0 + p1_h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (50, 50, 50), 1, cv2.LINE_AA)

    # Panel 2 (right 580px): Final bottle center relative to plate center
    p2_cx, p2_cy = 1080, 355
    scale_px_per_m = 2100.0
    cv2.circle(img, (p2_cx, p2_cy), int(round(PLATE_OUTER_RADIUS_M * scale_px_per_m)), (180, 180, 240), -1)
    cv2.circle(img, (p2_cx, p2_cy), int(round(PLATE_OUTER_RADIUS_M * scale_px_per_m)), (70, 70, 210), 2, cv2.LINE_AA)
    cv2.circle(img, (p2_cx, p2_cy), int(round(PLATE_ACCEPT_RADIUS_M * scale_px_per_m)), (40, 160, 60), 2, cv2.LINE_AA)
    cv2.line(img, (p2_cx - 230, p2_cy), (p2_cx + 230, p2_cy), (190, 190, 190), 1)
    cv2.line(img, (p2_cx, p2_cy - 230), (p2_cx, p2_cy + 230), (190, 190, 190), 1)

    dists = []
    for r in records:
        g = r["gate"]
        bc = g["bottle_center_world"]
        pc = g["plate_pos_world"]
        dx = bc[0] - pc[0]
        dy = bc[1] - pc[1]
        dists.append(g["final_center_to_plate_xy_m"])
        u = int(round(p2_cx - dy * scale_px_per_m))
        v = int(round(p2_cy - dx * scale_px_per_m))
        cv2.circle(img, (u, v), 5, (20, 130, 30), -1, cv2.LINE_AA)
        cv2.circle(img, (u, v), 5, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(img, "Final Bottle Center vs Plate Basin", (845, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
    mean_d = float(np.mean(dists)) if dists else 0.0
    max_d = float(np.max(dists)) if dists else 0.0
    cv2.putText(img, f"Red ring: Plate rim (10.3cm) | Green ring: Gate (9.0cm)", (820, 625),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (50, 50, 50), 1, cv2.LINE_AA)
    cv2.putText(img, f"Passed: {len(records)}/{len(records)} | mean err={mean_d*100:.1f}cm, max={max_d*100:.1f}cm",
                (820, 655), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 110, 30), 2, cv2.LINE_AA)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), img)


def main() -> int:
    out_dir = Path(args_cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = G1TableShelfEvalCfg(
        scene_preset="tabletop_reach",
        policy_variant="release",
        use_gpu_sonic=True,
        load_planner=True,
        randomize_objects=False,
        seed=args_cli.seed,
        device=args_cli.device,
    )
    env = G1TableShelfEvalEnv(env_cfg)
    expert = BottleToPlateExpert(env)

    if args_cli.mode == "verify_expert":
        print("=== [STEP 1 / GATE 0A] 7-Corner Wide-Distribution Expert Stress Test ===", flush=True)
        corners = StratifiedHomeResetSampler.corner_stress_samples()
        if args_cli.corners.strip():
            want = {int(x) for x in args_cli.corners.split(",") if x.strip()}
            corners = [c for c in corners if c.episode_slot in want]
        corner_summaries = []
        replay_candidates: list[tuple[EpisodeResetSample, np.ndarray]] = []
        passed_cnt = 0

        for smp in corners:
            res = run_expert_episode(env, expert, smp, record_video=True, video_stride_30hz=2)
            g = res["gate"]
            if g["passed"]:
                passed_cnt += 1
            vid_path = out_dir / "videos" / f"corner_{smp.episode_slot:02d}_{smp.label}.mp4"
            write_h264_mp4(res["video_frames"], vid_path, fps=15.0)

            summary = {
                "slot": smp.episode_slot,
                "label": smp.label,
                "sample": smp.to_dict(),
                "gate": g,
                "aborted_early": res["aborted_early"],
                "abort_reason": res["abort_reason"],
                "sim_duration_s": res["sim_duration_s"],
                "num_frames_30hz": res["num_frames_30hz"],
                "walk_dx_m": res["walk_dx_m"],
                "walk_dy_m": res["walk_dy_m"],
                "pelvis_post_walk_xy": res["pelvis_post_walk_xy"],
                "anchor_xy": res["anchor_xy"],
                "max_bottle_lift_m": res["max_bottle_lift_m"],
                "min_up_z": res["min_up_z"],
                "stage_transitions": res["stage_transitions"],
                "video": str(vid_path),
            }
            corner_summaries.append(summary)
            print(
                f"  [Corner {smp.episode_slot} {smp.label:28s}] passed={g['passed']} "
                f"(not_fallen={g['not_fallen']}, in_plate={g['bottle_in_plate']}, "
                f"d_plate={g['final_center_to_plate_xy_m']:.3f}m, walk=({res['walk_dx_m']:+.2f},{res['walk_dy_m']:+.2f})m, "
                f"t={res['sim_duration_s']:.1f}s, abort={res['abort_reason'] or 'none'})",
                flush=True,
            )
            if g["passed"] and len(replay_candidates) < 2:
                replay_candidates.append((smp, res["actions"]))

        print(f"=== [GATE 0A RESULT] {passed_cnt}/{len(corners)} corners passed ===", flush=True)

        print("=== [STEP 1 / GATE 0B] 30 Hz Open-Loop `step_vla_chunk` Replay Verification ===", flush=True)
        replay_summaries = []
        for smp, act30 in replay_candidates:
            rep = run_open_loop_replay_verification(env, smp, act30, record_video=True)
            rep_vid = out_dir / "videos" / f"replay_{smp.episode_slot:02d}_{smp.label}.mp4"
            write_h264_mp4(rep["video_frames"], rep_vid, fps=12.5)
            rg = rep["gate"]
            replay_summaries.append({"label": smp.label, "gate": rg, "video": str(rep_vid)})
            print(
                f"  [Replay {smp.episode_slot} {smp.label:28s}] passed={rg['passed']} "
                f"(not_fallen={rg['not_fallen']}, in_plate={rg['bottle_in_plate']}, "
                f"d_plate={rg['final_center_to_plate_xy_m']:.3f}m)",
                flush=True,
            )

        report = {
            "mode": "verify_expert",
            "corners_passed": passed_cnt,
            "corners_total": len(corners),
            "corners": corner_summaries,
            "replays": replay_summaries,
        }
        (out_dir / "verify_expert_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved verification summary to {out_dir / 'verify_expert_summary.json'}", flush=True)
        return 0 if (passed_cnt >= 5 and all(r["gate"]["passed"] for r in replay_summaries) and len(replay_summaries) > 0) else 2

    # ---- MODE: COLLECT (50 WIDE-DISTRIBUTION EPISODES) ----
    print(f"=== [STEP 2] Collecting {args_cli.num_episodes} Wide-Distribution Episodes ===", flush=True)
    sampler = StratifiedHomeResetSampler(num_episodes=args_cli.num_episodes, seed=args_cli.seed)
    npz_dir = out_dir / "npz"
    vid_dir = out_dir / "videos"
    npz_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)

    collected_records: list[dict[str, Any]] = []
    total_attempts = 0
    t_all = time.perf_counter()

    slot_start = max(0, int(args_cli.slot_start))
    slot_end = int(args_cli.num_episodes) if int(args_cli.slot_end) < 0 else min(int(args_cli.num_episodes), int(args_cli.slot_end))
    print(f"=== Shard slots [{slot_start}, {slot_end}) of {args_cli.num_episodes} ===", flush=True)
    for slot in range(slot_start, slot_end):
        ep_npz = npz_dir / f"episode_{slot:03d}.npz"
        if args_cli.resume and ep_npz.exists():
            try:
                with np.load(ep_npz, allow_pickle=True) as z:
                    meta = json.loads(str(z["metadata_json"].item()))
                collected_records.append(meta)
                print(f"  [Slot {slot:02d}] Resumed existing {ep_npz.name}", flush=True)
                continue
            except Exception as e:
                print(f"  [Slot {slot:02d}] Removing corrupt {ep_npz.name} ({e}); re-collecting...", flush=True)
                ep_npz.unlink(missing_ok=True)

        save_vid = args_cli.save_all_videos or (slot < 6) or (slot % 10 == 0)
        slot_ok = False
        for retry in range(args_cli.max_retries_per_slot):
            total_attempts += 1
            smp = sampler.get_slot_sample(slot, retry_idx=retry)
            res = run_expert_episode(env, expert, smp, record_video=save_vid, video_stride_30hz=2)
            g = res["gate"]
            print(
                f"  [Slot {slot:02d} try {retry + 1}/{args_cli.max_retries_per_slot} {smp.label:12s}] "
                f"passed={g['passed']} (not_fallen={g['not_fallen']}, in_plate={g['bottle_in_plate']}, "
                f"d_plate={g['final_center_to_plate_xy_m']:.3f}m, walk_dx={res['walk_dx_m']:+.2f}m, "
                f"frames={res['num_frames_30hz']}, wall={res['wall_s']:.1f}s, abort={res['abort_reason'] or 'none'})",
                flush=True,
            )
            if g["passed"]:
                save_episode_npz(ep_npz, res, args_cli.prompt, slot)
                if save_vid:
                    write_h264_mp4(res["video_frames"], vid_dir / f"ep_{slot:03d}_{smp.label}.mp4", fps=15.0)
                collected_records.append(
                    {
                        "episode_index": slot,
                        "prompt": args_cli.prompt,
                        "sample": smp.to_dict(),
                        "gate": g,
                        "sim_duration_s": res["sim_duration_s"],
                        "num_frames_30hz": res["num_frames_30hz"],
                        "walk_dx_m": res["walk_dx_m"],
                        "walk_dy_m": res["walk_dy_m"],
                        "pelvis_post_walk_xy": res["pelvis_post_walk_xy"],
                        "anchor_xy": res["anchor_xy"],
                        "attempts_used": retry + 1,
                    }
                )
                slot_ok = True
                break
        if not slot_ok:
            print(f"  [ERROR] Slot {slot:02d} failed all {args_cli.max_retries_per_slot} attempts!", flush=True)

    if slot_start == 0 and slot_end == args_cli.num_episodes:
        render_distribution_coverage_plot(collected_records, out_dir / f"distribution_coverage_{args_cli.num_episodes}eps.png")

    # Compute distribution coverage statistics
    r_xs = [r["sample"]["robot_xy_yaw"][0] for r in collected_records]
    r_ys = [r["sample"]["robot_xy_yaw"][1] for r in collected_records]
    r_yaws = [math.degrees(r["sample"]["robot_xy_yaw"][2]) for r in collected_records]
    b_xs = [r["sample"]["bottle_xy_yaw"][0] for r in collected_records]
    b_ys = [r["sample"]["bottle_xy_yaw"][1] for r in collected_records]
    p_xs = [r["sample"]["plate_xy_yaw"][0] for r in collected_records]
    p_ys = [r["sample"]["plate_xy_yaw"][1] for r in collected_records]
    frames_list = [r["num_frames_30hz"] for r in collected_records]

    summary = {
        "prompt": args_cli.prompt,
        "target_episodes": args_cli.num_episodes,
        "collected_episodes": len(collected_records),
        "total_attempts": total_attempts,
        "first_try_pass_rate": round(
            sum(1 for r in collected_records if r.get("attempts_used", 1) == 1) / max(1, len(collected_records)), 4
        ),
        "overall_attempt_pass_rate": round(len(collected_records) / max(1, total_attempts), 4),
        "total_frames_30hz": int(sum(frames_list)),
        "mean_frames_30hz": round(float(np.mean(frames_list)), 1) if frames_list else 0.0,
        "total_wall_min": round((time.perf_counter() - t_all) / 60.0, 2),
        "coverage_ranges": {
            "robot_x_m": [round(min(r_xs), 4), round(max(r_xs), 4)] if r_xs else [],
            "robot_y_m": [round(min(r_ys), 4), round(max(r_ys), 4)] if r_ys else [],
            "robot_yaw_deg": [round(min(r_yaws), 2), round(max(r_yaws), 2)] if r_yaws else [],
            "bottle_x_m": [round(min(b_xs), 4), round(max(b_xs), 4)] if b_xs else [],
            "bottle_y_m": [round(min(b_ys), 4), round(max(b_ys), 4)] if b_ys else [],
            "plate_x_m": [round(min(p_xs), 4), round(max(p_xs), 4)] if p_xs else [],
            "plate_y_m": [round(min(p_ys), 4), round(max(p_ys), 4)] if p_ys else [],
        },
        "episodes": collected_records,
    }
    sum_name = "collection_summary.json" if (slot_start == 0 and slot_end == args_cli.num_episodes) else f"shard_{slot_start:03d}_{slot_end:03d}_summary.json"
    (out_dir / sum_name).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"=== [STEP 2 DONE] Collected {len(collected_records)}/{args_cli.num_episodes} episodes "
        f"in {total_attempts} attempts ({summary['total_wall_min']:.1f} min), "
        f"total_frames={summary['total_frames_30hz']} ===",
        flush=True,
    )
    return 0 if len(collected_records) == (slot_end - slot_start) else 1


if __name__ == "__main__":
    rc = 0
    try:
        rc = main()
    except BaseException:
        tb = traceback.format_exc()
        err_file = Path(args_cli.out_dir) / "error.log"
        err_file.parent.mkdir(parents=True, exist_ok=True)
        err_file.write_text(tb, encoding="utf-8")
        os.write(1, (f"\n=== FATAL EXCEPTION (also saved to {err_file}) ===\n" + tb + "\n").encode("utf-8"))
        sys.stdout.flush()
        sys.stderr.flush()
        rc = 1
    finally:
        try:
            simulation_app.close()
        except Exception:
            pass
    sys.exit(rc)
