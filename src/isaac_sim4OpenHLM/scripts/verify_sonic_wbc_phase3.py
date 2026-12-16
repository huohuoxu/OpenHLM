#!/usr/bin/env python3
"""Phase 3 Closed-Loop Verification: SONIC 50 Hz Whole-Body Controller + Kinematic Planner
inside Isaac Sim 6.0.1 / Isaac Lab 6.1.17 on Unitree G1 EDU U8 + BrainCo Revo2.

4-Stage Continuous Closed-Loop Stress Test (200 Hz physics, decimation=4 -> 50 Hz SONIC):
  Stage 1 (0.0 - 2.0 s): Free-base upright standing balance under full gravity (IDLE)
  Stage 2 (2.0 - 5.5 s): Bipedal walking toward table (SLOW_WALK -> automatic stop at table)
  Stage 3 (5.5 - 8.0 s): Upper-body 17-DoF bimanual pre-grasp reach around box + Revo2 open
  Stage 4 (8.0 - 11.5 s): Bimanual lift trajectory + Revo2 6-ch/hand grasp + 10 mimic + 54-D state
"""

import argparse
import math
import os
import sys
import traceback

sys.path.insert(0, "/home/daji/users/xuyan/my_project/G1/OpenHLM/src")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Phase 3 SONIC 50 Hz closed-loop verification in Isaac Sim")
parser.add_argument(
    "--policy_variant",
    type=str,
    default="sonic_v1_1",
    choices=["sonic_v1_1", "release", "low_latency"],
    help="Pre-installed SONIC ONNX policy variant on .172",
)
parser.add_argument("--cpu_ort", action="store_true", help="Force ONNX Runtime CPUExecutionProvider")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Imports below require a running SimulationApp."""

import cv2
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils.configclass import configclass

from isaac_sim4OpenHLM.config.g1_edu_u8_revo2_cfg import (
    BODY_JOINT_NAMES_29,
    G1_EDU_U8_REVO2_CFG,
    G1EduU8VLAInterfaceCfg,
    HAND_MIMIC_RATIOS,
    LEFT_HAND_ACTIVE_JOINTS_6,
    RIGHT_HAND_ACTIVE_JOINTS_6,
    SONIC_DEFAULT_ANGLES_29,
    TACTILE_LINK_NAMES_10,
    make_camera_cfgs,
    make_tactile_sensor_cfg,
    pack_vla_state,
)
from isaac_sim4OpenHLM.controllers.sonic_wbc import (
    LocomotionMode,
    SonicWBCConfig,
    SonicWholeBodyController,
    quat_yaw,
    xyzw_to_wxyz,
)


def compute_lookat_quat_opengl_xyzw(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])):
    """Return quaternion (x, y, z, w) for an OpenGL camera (+X right, +Y up, -Z forward)."""
    f = target - eye
    f = f / np.linalg.norm(f)
    r = np.cross(f, up)
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    R = np.stack([r, u, -f], axis=1)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return (float(x), float(y), float(z), float(w))


def make_phase3_robot_cfg() -> ArticulationCfg:
    cfg = G1_EDU_U8_REVO2_CFG.copy()
    cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    return cfg


@configclass
class Phase3SonicSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=1800.0, color=(0.95, 0.97, 1.0)),
    )
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.DistantLightCfg(intensity=2200.0, color=(1.0, 0.98, 0.95)),
    )

    robot: ArticulationCfg = make_phase3_robot_cfg()

    # Table ahead of the robot: front edge at x = 1.25 m, top at z = 0.76 m (dark walnut wood contrast)
    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.75, 1.10, 0.76),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.14, 0.11, 0.09), roughness=0.65),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.625, 0.0, 0.38)),
    )

    # Cardboard box sitting near the front edge of the table (corrugated brown kraft cardboard)
    cardboard_box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CardboardBox",
        spawn=sim_utils.CuboidCfg(
            size=(0.24, 0.28, 0.18),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, linear_damping=0.2, angular_damping=0.2
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.8),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.33, 0.14), roughness=0.78),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.40, 0.0, 0.855)),
    )

    head_camera: CameraCfg = make_camera_cfgs(width=480, height=360)["head_camera"]
    left_wrist_camera: CameraCfg = make_camera_cfgs(width=480, height=360)["left_wrist_camera"]
    right_wrist_camera: CameraCfg = make_camera_cfgs(width=480, height=360)["right_wrist_camera"]

    third_person_camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/ThirdPersonCam",
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, horizontal_aperture=32.0, vertical_aperture=24.0, clipping_range=(0.05, 50.0)
        ),
        width=640,
        height=480,
        data_types=["rgb"],
        offset=CameraCfg.OffsetCfg(
            pos=(1.95, -2.15, 1.45),
            rot=compute_lookat_quat_opengl_xyzw(np.array([1.95, -2.15, 1.45]), np.array([0.75, 0.0, 0.78])),
            convention="opengl",
        ),
    )

    tactile_sensor: ContactSensorCfg = make_tactile_sensor_cfg()


def to_torch(x) -> torch.Tensor:
    return x.torch if hasattr(x, "torch") else x


def rgb_to_bgr(rgb_data, label: str | None = None, sublabel: str | None = None) -> np.ndarray:
    t = to_torch(rgb_data)
    img = t[0, :, :, :3].detach().cpu().numpy()
    if img.dtype != np.uint8:
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if label is not None:
        h_box = 52 if sublabel else 30
        cv2.rectangle(bgr, (0, 0), (bgr.shape[1], h_box), (0, 0, 0), -1)
        cv2.putText(bgr, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
        if sublabel:
            cv2.putText(bgr, sublabel, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 255, 220), 1)
    return bgr


def cosine_interp(a: np.ndarray, b: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth cosine interpolation between a and b, returning (val, dval_dalpha)."""
    u = min(max(alpha, 0.0), 1.0)
    s = 0.5 * (1.0 - math.cos(math.pi * u))
    ds_du = 0.5 * math.pi * math.sin(math.pi * u) if 0.0 < u < 1.0 else 0.0
    return a + (b - a) * s, (b - a) * ds_du


def main():
    physics_dt = 1.0 / 200.0
    decimation = 4  # 200 Hz / 4 = exact 50 Hz SONIC control
    control_dt = physics_dt * decimation  # 0.02 s

    sim_cfg = SimulationCfg(dt=physics_dt, render_interval=decimation, device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    scene_cfg = Phase3SonicSceneCfg(num_envs=1, env_spacing=4.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    robot = scene["robot"]
    tactile = scene["tactile_sensor"]
    box = scene["cardboard_box"]

    joint_names = list(robot.joint_names)
    tactile_body_names = list(tactile.body_names)
    j_idx = {n: i for i, n in enumerate(joint_names)}
    body_sim_idx = np.array([j_idx[n] for n in BODY_JOINT_NAMES_29], dtype=np.int64)
    lh_sim_idx = np.array([j_idx[n] for n in LEFT_HAND_ACTIVE_JOINTS_6], dtype=np.int64)
    rh_sim_idx = np.array([j_idx[n] for n in RIGHT_HAND_ACTIVE_JOINTS_6], dtype=np.int64)
    tactile_reorder = np.array([tactile_body_names.index(n) for n in TACTILE_LINK_NAMES_10], dtype=np.int64)

    # Reset robot cleanly to exact SONIC default standing pose
    init_q = torch.zeros((1, len(joint_names)), device=sim.device, dtype=torch.float32)
    init_q[0, body_sim_idx] = torch.tensor(SONIC_DEFAULT_ANGLES_29, device=sim.device, dtype=torch.float32)
    robot.write_joint_position_to_sim_index(position=init_q)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(init_q))
    robot.set_joint_position_target_index(target=init_q)
    scene.write_data_to_sim()
    # 5 warmup physics steps to settle feet gently onto z=0.0 before starting 50 Hz loop
    for _ in range(5):
        sim.step(render=False)
        scene.update(physics_dt)
    sim.render()
    scene.update(physics_dt)

    # Initialize pure-Python SONIC 50 Hz controller (ONNX Runtime GPU, zero TRT/C++/DDS)
    wbc_cfg = SonicWBCConfig(
        policy_variant=args_cli.policy_variant,
        use_gpu=not args_cli.cpu_ort,
        planner_use_gpu=not args_cli.cpu_ort,
    )
    wbc = SonicWholeBodyController(wbc_cfg)
    print(
        f"=== Loaded SONIC WBC ({args_cli.policy_variant}) | "
        f"enc={wbc.encoder_sess.get_providers()[0]}, dec={wbc.decoder_sess.get_providers()[0]}, "
        f"planner={wbc.planner.active_provider} ==="
    )

    def read_robot_state():
        root_pos = to_torch(robot.data.root_pos_w)[0].detach().cpu().numpy().astype(np.float64)
        root_quat_xyzw = to_torch(robot.data.root_quat_w)[0].detach().cpu().numpy().astype(np.float64)
        root_quat_wxyz = xyzw_to_wxyz(root_quat_xyzw)
        root_ang_vel_b = to_torch(robot.data.root_ang_vel_b)[0].detach().cpu().numpy().astype(np.float64)
        root_lin_vel_w = to_torch(robot.data.root_lin_vel_w)[0].detach().cpu().numpy().astype(np.float64)
        q_all = to_torch(robot.data.joint_pos)[0].detach().cpu().numpy().astype(np.float64)
        dq_all = to_torch(robot.data.joint_vel)[0].detach().cpu().numpy().astype(np.float64)
        body_q_hw = q_all[body_sim_idx]
        body_dq_hw = dq_all[body_sim_idx]
        lh_q_6 = q_all[lh_sim_idx]
        rh_q_6 = q_all[rh_sim_idx]
        tactile_raw = to_torch(tactile.data.net_forces_w)[0].norm(dim=-1).detach().cpu().numpy()
        tactile_10 = tactile_raw[tactile_reorder]
        qx, qy, qz, qw = root_quat_xyzw
        up_z = float(1.0 - 2.0 * (qx * qx + qy * qy))
        return {
            "root_pos": root_pos,
            "root_quat_wxyz": root_quat_wxyz,
            "root_ang_vel_b": root_ang_vel_b,
            "root_lin_vel_w": root_lin_vel_w,
            "body_q_hw": body_q_hw,
            "body_dq_hw": body_dq_hw,
            "lh_q_6": lh_q_6,
            "rh_q_6": rh_q_6,
            "q_all": q_all,
            "tactile_10": tactile_10,
            "up_z": up_z,
            "yaw": quat_yaw(root_quat_wxyz),
        }

    st0 = read_robot_state()
    init_plan_ms = wbc.reset(st0["root_quat_wxyz"], st0["root_ang_vel_b"], st0["body_q_hw"], st0["body_dq_hw"])
    print(f"Initial planner IDLE rollout done in {init_plan_ms:.1f} ms (init pelvis={st0['root_pos'].round(3)})")

    # Upper-body reference poses (17 DoF in MuJoCo order: waist[3], left_arm[7], right_arm[7])
    upper_default = SONIC_DEFAULT_ANGLES_29[12:29].copy()
    # Stage 3: Pre-grasp bimanual reach forward around box sides (arms forward, palms facing inward)
    upper_reach = np.array(
        [
            0.0, 0.0, 0.06,                             # waist: yaw, roll, slight forward pitch
            -0.55, 0.18, -0.08, 0.55, 0.0, 0.0, 0.0,    # left arm reaching forward
            -0.55, -0.18, 0.08, 0.55, 0.0, 0.0, 0.0,    # right arm reaching forward
        ],
        dtype=np.float64,
    )
    # Stage 4: Bimanual squeeze & lift upward (demonstrating coordinated torso+arm lift under SONIC balance)
    upper_lift = np.array(
        [
            0.0, 0.0, -0.04,                            # waist straightens up for lift
            -1.05, 0.05, 0.12, 0.95, 0.0, 0.0, 0.0,     # left arm lifted & slightly inward
            -1.05, -0.05, -0.12, 0.95, 0.0, 0.0, 0.0,   # right arm lifted & slightly inward
        ],
        dtype=np.float64,
    )
    hand_open_6 = np.array([0.05, 0.20, 0.05, 0.05, 0.05, 0.05], dtype=np.float64)
    hand_grasp_6 = np.array([0.72, 0.85, 1.05, 1.05, 1.05, 1.05], dtype=np.float64)

    out_dir = "/home/daji/users/xuyan/my_project/G1/OpenHLM/src/isaac_sim4OpenHLM/outputs"
    os.makedirs(out_dir, exist_ok=True)
    video_path = os.path.join(out_dir, "phase3_sonic_closedloop.mp4")
    vw = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 480))

    total_ticks = 575  # 11.5 seconds @ 50 Hz
    target_stop_x = 0.88  # stop ~37 cm in front of table edge (x = 1.25 m)
    arrived_at_table = False
    arrival_tick = None

    # Metrics & keyframe capture
    enc_times, dec_times, plan_times, total_times = [], [], [], []
    stage_stats = {1: [], 2: [], 3: [], 4: []}
    keyframes = {}
    keyframe_ticks = {
        50: "1. Stand (t=1.0s, IDLE)",
        170: "2. Walk Mid (t=3.4s, SLOW_WALK)",
        270: "3. Stop at Table (t=5.4s, IDLE)",
        385: "4. Reach Arms (t=7.7s, UB+Open)",
        475: "5. Bimanual Lift (t=9.5s, Grasp)",
        565: "6. Lift Hold (t=11.3s, Stable)",
    }
    four_view_saved = False
    upper_track_err_s3 = []
    upper_track_err_s4 = []
    vla_54_verified = False

    cmd_tensor = torch.zeros((1, len(joint_names)), device=sim.device, dtype=torch.float32)

    for tick in range(total_ticks):
        t_sec = tick * control_dt
        st = read_robot_state()

        # ----- 4-Stage Closed-Loop Scenario State Machine -----
        if tick < 100:
            stage = 1
            mode_str = "IDLE (Stand)"
            wbc.set_locomotion_command(LocomotionMode.IDLE, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), speed=-1.0)
            wbc.set_upper_body_target(None)
            wbc.set_hand_targets(hand_open_6, hand_open_6)
        elif tick < 280:
            stage = 2
            if not arrived_at_table and st["root_pos"][0] < target_stop_x:
                mode_str = "SLOW_WALK -> Table"
                # Mild lateral heading correction toward y = 0 (table center)
                y_err = -st["root_pos"][1]
                dir_y = float(np.clip(0.35 * y_err, -0.25, 0.25))
                wbc.set_locomotion_command(
                    LocomotionMode.SLOW_WALK,
                    movement_direction=(1.0, dir_y, 0.0),
                    facing_direction=(1.0, 0.0, 0.0),
                    speed=0.42,
                )
            else:
                if not arrived_at_table:
                    arrived_at_table = True
                    arrival_tick = tick
                    print(f"  [Stage 2] Arrived at table at t={t_sec:.2f}s, pelvis={st['root_pos'].round(3)} -> braking to IDLE")
                mode_str = "IDLE (Braked)"
                wbc.set_locomotion_command(LocomotionMode.IDLE, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), speed=-1.0)
            wbc.set_upper_body_target(None)
            wbc.set_hand_targets(hand_open_6, hand_open_6)
        elif tick < 400:
            stage = 3
            mode_str = "IDLE + Reach (UB 17D)"
            wbc.set_locomotion_command(LocomotionMode.IDLE, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), speed=-1.0)
            ramp_dur = 1.6  # seconds
            alpha = (tick - 280) * control_dt / ramp_dur
            u_q, u_dq_da = cosine_interp(upper_default, upper_reach, alpha)
            u_dq = u_dq_da / ramp_dur
            wbc.set_upper_body_target(u_q, u_dq)
            wbc.set_hand_targets(hand_open_6, hand_open_6)
            if alpha >= 1.0:
                upper_track_err_s3.append(float(np.abs(st["body_q_hw"][12:29] - upper_reach).mean()))
        else:
            stage = 4
            mode_str = "IDLE + Lift + Revo2"
            wbc.set_locomotion_command(LocomotionMode.IDLE, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), speed=-1.0)
            ramp_dur = 1.8  # seconds
            alpha = (tick - 400) * control_dt / ramp_dur
            u_q, u_dq_da = cosine_interp(upper_reach, upper_lift, alpha)
            u_dq = u_dq_da / ramp_dur
            h_q, _ = cosine_interp(hand_open_6, hand_grasp_6, min(alpha * 1.5, 1.0))
            wbc.set_upper_body_target(u_q, u_dq)
            wbc.set_hand_targets(h_q, h_q)
            if alpha >= 1.0:
                upper_track_err_s4.append(float(np.abs(st["body_q_hw"][12:29] - upper_lift).mean()))

        # Execute 1 exact 50 Hz SONIC step (exercise unified 44-D VLA action path on final 25 ticks!)
        if tick >= 550:
            body_cmd_29 = SONIC_DEFAULT_ANGLES_29.copy()
            body_cmd_29[12:29] = upper_lift
            action_44 = pack_vla_state(
                body_cmd_29,
                hand_grasp_6,
                hand_grasp_6,
                np.zeros(3, dtype=np.float32),
                cfg=G1EduU8VLAInterfaceCfg(include_tactile=False),
            )
            out = wbc.step_vla_action_44(
                action_44, st["root_quat_wxyz"], st["root_ang_vel_b"], st["body_q_hw"], st["body_dq_hw"]
            )
        else:
            out = wbc.step(st["root_quat_wxyz"], st["root_ang_vel_b"], st["body_q_hw"], st["body_dq_hw"])
        tm = out["timing_ms"]
        enc_times.append(tm["encoder_ms"])
        dec_times.append(tm["decoder_ms"])
        if tm["planner_ms"] > 0.0:
            plan_times.append(tm["planner_ms"])
        total_times.append(tm["total_ms"])

        # Verify 54-D / 44-D state packing live in the loop
        if not vla_54_verified and stage == 4:
            root_3 = np.array([st["root_lin_vel_w"][0], st["root_lin_vel_w"][1], st["root_ang_vel_b"][2]], dtype=np.float32)
            s44 = pack_vla_state(st["body_q_hw"], st["lh_q_6"], st["rh_q_6"], root_3, st["tactile_10"], G1EduU8VLAInterfaceCfg(include_tactile=False))
            s54 = pack_vla_state(st["body_q_hw"], st["lh_q_6"], st["rh_q_6"], root_3, st["tactile_10"], G1EduU8VLAInterfaceCfg(include_tactile=True))
            assert s44.shape == (44,) and s54.shape == (54,) and np.isfinite(s54).all()
            vla_54_verified = True

        # Apply 29-DoF SONIC target + 12-DoF Revo2 active hand target into 51-DoF Isaac Sim robot
        cmd_tensor.zero_()
        cmd_tensor[0, body_sim_idx] = torch.tensor(out["body_q_target_hw_29"], device=sim.device, dtype=torch.float32)
        cmd_tensor[0, lh_sim_idx] = torch.tensor(out["left_hand_target_6"], device=sim.device, dtype=torch.float32)
        cmd_tensor[0, rh_sim_idx] = torch.tensor(out["right_hand_target_6"], device=sim.device, dtype=torch.float32)

        need_render = (tick % 2 == 0) or (tick in keyframe_ticks) or (tick == 490)
        for sub in range(decimation):
            robot.set_joint_position_target_index(target=cmd_tensor)
            scene.write_data_to_sim()
            sim.step(render=(need_render and sub == decimation - 1))
            scene.update(physics_dt)

        # Record stage telemetry
        st_post = read_robot_state()
        stage_stats[stage].append(
            (st_post["root_pos"][0], st_post["root_pos"][1], st_post["root_pos"][2], st_post["up_z"], st_post["yaw"])
        )

        # Fail fast if robot collapses
        assert st_post["root_pos"][2] > 0.45 and st_post["up_z"] > 0.70, (
            f"Robot fell at tick={tick} (t={t_sec:.2f}s, stage={stage}): "
            f"pos={st_post['root_pos'].round(3)}, up_z={st_post['up_z']:.3f}"
        )

        # Record 25 fps video frame & keyframes
        if need_render:
            sub_txt = (
                f"x={st_post['root_pos'][0]:+.2f}m y={st_post['root_pos'][1]:+.2f}m "
                f"z={st_post['root_pos'][2]:.2f}m up={st_post['up_z']:.3f} | {mode_str}"
            )
            if tick % 2 == 0:
                frame_vid = rgb_to_bgr(
                    scene["third_person_camera"].data.output["rgb"],
                    f"Phase 3 SONIC 50Hz ({args_cli.policy_variant}) t={t_sec:.2f}s",
                    sub_txt,
                )
                vw.write(frame_vid)
            if tick in keyframe_ticks:
                keyframes[tick] = rgb_to_bgr(
                    scene["third_person_camera"].data.output["rgb"],
                    keyframe_ticks[tick],
                    sub_txt,
                )
            if tick == 490 and not four_view_saved:
                img_h = rgb_to_bgr(scene["head_camera"].data.output["rgb"], "head_camera (at table, lift)")
                img_lw = rgb_to_bgr(scene["left_wrist_camera"].data.output["rgb"], "left_wrist_camera (Revo2 grasp)")
                img_rw = rgb_to_bgr(scene["right_wrist_camera"].data.output["rgb"], "right_wrist_camera (Revo2 grasp)")
                img_3p = cv2.resize(
                    rgb_to_bgr(scene["third_person_camera"].data.output["rgb"], "3rd-person (t=9.8s, lift)"),
                    (480, 360),
                )
                grid4 = np.vstack([np.hstack([img_h, img_lw]), np.hstack([img_rw, img_3p])])
                four_path = os.path.join(out_dir, "phase3_sonic_4views.png")
                cv2.imwrite(four_path, grid4)
                print(f"Saved 4-view snapshot: {four_path}")
                four_view_saved = True

        if tick % 50 == 0 or tick == total_ticks - 1:
            print(
                f"  t={t_sec:5.2f}s [S{stage} {mode_str:20s}] "
                f"pos=({st_post['root_pos'][0]:+.3f}, {st_post['root_pos'][1]:+.3f}, {st_post['root_pos'][2]:.3f}) "
                f"up_z={st_post['up_z']:.4f} yaw={math.degrees(st_post['yaw']):+5.1f}deg "
                f"dt_ctrl={tm['total_ms']:.2f}ms"
            )

    vw.release()

    # Save 2x3 keyframe filmstrip
    ordered_kf = [keyframes[k] for k in sorted(keyframes.keys())]
    if len(ordered_kf) == 6:
        kf_small = [cv2.resize(im, (480, 360)) for im in ordered_kf]
        filmstrip = np.vstack([np.hstack(kf_small[0:3]), np.hstack(kf_small[3:6])])
        film_path = os.path.join(out_dir, "phase3_sonic_filmstrip.png")
        cv2.imwrite(film_path, filmstrip)
        print(f"Saved 6-keyframe filmstrip: {film_path}")

    # Check Revo2 hand mimic ratios at final lifted-grasp pose!
    st_end = read_robot_state()
    q_end = st_end["q_all"]
    mimic_errs = []
    for distal_name, (prox_name, ratio) in HAND_MIMIC_RATIOS.items():
        qp = float(q_end[j_idx[prox_name]])
        qd = float(q_end[j_idx[distal_name]])
        if abs(qp) > 0.1:
            mimic_errs.append(abs((qd / qp) - ratio))
    max_mimic_err = max(mimic_errs) if mimic_errs else float("nan")

    # Summary statistics per stage
    print("\n================ PHASE 3 CLOSED-LOOP SUMMARY ================")
    for s in (1, 2, 3, 4):
        arr = np.array(stage_stats[s])
        print(
            f"  Stage {s}: x=[{arr[:,0].min():+.3f}, {arr[:,0].max():+.3f}]m, "
            f"|y|_max={np.abs(arr[:,1]).max():.3f}m, "
            f"z=[{arr[:,2].min():.3f}, {arr[:,2].max():.3f}]m, "
            f"up_z_min={arr[:,3].min():.4f}"
        )
    s2_arr = np.array(stage_stats[2])
    walk_dx = float(s2_arr[-1, 0] - np.array(stage_stats[1])[-1, 0])
    print(f"  Walking displacement delta_x = {walk_dx:+.3f} m (arrived_at_table={arrived_at_table})")
    print(
        f"  Upper-body 17-DoF mean abs tracking error: "
        f"Stage3(reach)={np.mean(upper_track_err_s3):.4f} rad, Stage4(lift)={np.mean(upper_track_err_s4):.4f} rad"
    )
    print(f"  Revo2 10-mimic max ratio error during closed-loop grasp: {max_mimic_err:.4f}")
    print(
        f"  50 Hz Runtime Latency (GPU ORT, no TRT/C++/DDS): "
        f"enc={np.mean(enc_times[5:]):.2f} ms, dec={np.mean(dec_times[5:]):.2f} ms, "
        f"non-replan total={np.mean([t for t in total_times[5:] if t < 15.0]):.2f} ms (budget 20.0 ms), "
        f"replan avg={np.mean(plan_times):.1f} ms ({len(plan_times)} replans)"
    )
    print(f"  54-D / 44-D VLA state packing verified={vla_54_verified}, video={video_path}")
    assert walk_dx >= 0.60, f"Expected walking delta_x >= 0.60 m, got {walk_dx:.3f} m"
    assert max_mimic_err < 0.08, f"Mimic ratio drift too high: {max_mimic_err}"
    print("=== [PASS] PHASE 3 SONIC 50 HZ CLOSED-LOOP VERIFICATION PASSED! ===")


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
