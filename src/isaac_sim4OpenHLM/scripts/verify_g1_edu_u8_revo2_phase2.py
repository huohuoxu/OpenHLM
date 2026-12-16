#!/usr/bin/env python3
"""Phase 2 end-to-end verification for G1 EDU U8 + BrainCo Revo2 USD in Isaac Sim 6.0.1 / Isaac Lab 6.1.17:
  Test A: Articulation & 51 revolute joints (29 body + 12 active hand + 10 mimic distal) + 10 tactile bodies
  Test B: PhysxMimicJointAPI ratio & sign verification across all 10 distal finger joints
  Test C: 10-fingertip ContactSensor tactile response (open hand vs right-hand cylinder grasp)
  Test D: Unified 44-D action / 44-D & 54-D (toggleable 10-D tactile) VLA state codec
  Visual: 3-camera + 3rd-person RTX render (zero pose + fist/grasp views) for MuJoCo alignment comparison
"""

import argparse
import math
import os
import sys
import traceback

sys.path.insert(0, "/home/daji/users/xuyan/my_project/G1/OpenHLM/src")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Phase 2 verification for G1 EDU U8 + BrainCo Revo2 USD")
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
    TACTILE_LINK_NAMES_10,
    make_camera_cfgs,
    make_tactile_sensor_cfg,
    pack_vla_state,
    unpack_vla_action,
)


def make_verify_robot_cfg() -> ArticulationCfg:
    """Zero-pose floating robot with gravity disabled for isolated camera/mimic/tactile checks."""
    cfg = G1_EDU_U8_REVO2_CFG.copy()
    cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    cfg.spawn = G1_EDU_U8_REVO2_CFG.spawn.copy()
    cfg.spawn.articulation_props = G1_EDU_U8_REVO2_CFG.spawn.articulation_props.copy()
    cfg.spawn.rigid_props = G1_EDU_U8_REVO2_CFG.spawn.rigid_props.copy()
    cfg.spawn.rigid_props.disable_gravity = True
    cfg.spawn.articulation_props.fix_root_link = False
    cfg.init_state = ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.793),
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    )
    return cfg


def compute_lookat_quat_opengl_xyzw(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])):
    """Return quaternion (x, y, z, w) for an OpenGL camera (+X right, +Y up, -Z forward), matching Isaac Lab 6.1.17."""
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


@configclass
class Phase2VerifySceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=1800.0, color=(0.95, 0.97, 1.0)),
    )
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.DistantLightCfg(intensity=2200.0, color=(1.0, 0.98, 0.95)),
    )
    robot: ArticulationCfg = make_verify_robot_cfg()

    # Test cylinder initially parked away, then moved into right palm for tactile verification
    test_cylinder = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/TestCylinder",
        spawn=sim_utils.CylinderCfg(
            radius=0.026,
            height=0.14,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.18, 0.15), roughness=0.35),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0, 0.0, 0.5)),
    )

    head_camera: CameraCfg = make_camera_cfgs()["head_camera"]
    left_wrist_camera: CameraCfg = make_camera_cfgs()["left_wrist_camera"]
    right_wrist_camera: CameraCfg = make_camera_cfgs()["right_wrist_camera"]

    third_person_camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/ThirdPersonCam",
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=28.0, horizontal_aperture=32.0, vertical_aperture=24.0, clipping_range=(0.05, 50.0)
        ),
        width=480,
        height=360,
        data_types=["rgb"],
        offset=CameraCfg.OffsetCfg(
            pos=(1.65, 1.15, 1.25),
            rot=compute_lookat_quat_opengl_xyzw(np.array([1.65, 1.15, 1.25]), np.array([0.0, 0.0, 0.78])),
            convention="opengl",
        ),
    )

    tactile_sensor: ContactSensorCfg = make_tactile_sensor_cfg()


def to_torch(x) -> torch.Tensor:
    return x.torch if hasattr(x, "torch") else x


def to_bgr_labeled(rgb_data, label: str) -> np.ndarray:
    t = to_torch(rgb_data)
    img = t[0, :, :, :3].detach().cpu().numpy()
    if img.dtype != np.uint8:
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.rectangle(bgr, (0, 0), (330, 30), (0, 0, 0), -1)
    cv2.putText(bgr, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    return bgr


def pin_robot_root(robot, root_pose: torch.Tensor, root_vel: torch.Tensor):
    robot.write_root_pose_to_sim_index(root_pose=root_pose)
    robot.write_root_velocity_to_sim_index(root_velocity=root_vel)


def main():
    sim_cfg = SimulationCfg(dt=1.0 / 200.0, render_interval=4, device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    scene_cfg = Phase2VerifySceneCfg(num_envs=1, env_spacing=3.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    robot = scene["robot"]
    tactile = scene["tactile_sensor"]
    cyl = scene["test_cylinder"]

    joint_names = list(robot.joint_names)
    body_names = list(robot.body_names)
    tactile_body_names = list(tactile.body_names)
    total_mass = float(to_torch(robot.data.body_mass).sum().item())

    print("=== [TEST A] Articulation & Sensor Summary ===")
    print(f"Total joints: {len(joint_names)} (expected 51 = 29 body + 12 active hand + 10 mimic distal)")
    print(f"Total bodies: {len(body_names)}")
    print(f"Total robot mass (kg): {total_mass:.3f}")
    print(f"Default root pose (xyz + xyzw): {to_torch(robot.data.default_root_pose)[0].cpu().numpy().round(4)}")
    print(f"Tactile sensor matched bodies ({len(tactile_body_names)}): {tactile_body_names}")

    j_idx = {n: i for i, n in enumerate(joint_names)}
    b_idx = {n: i for i, n in enumerate(body_names)}
    for req in BODY_JOINT_NAMES_29 + LEFT_HAND_ACTIVE_JOINTS_6 + RIGHT_HAND_ACTIVE_JOINTS_6 + list(HAND_MIMIC_RATIOS.keys()):
        assert req in j_idx, f"Missing expected joint: {req}"
    assert len(joint_names) == 51, f"Expected 51 joints, got {len(joint_names)}"
    assert len(tactile_body_names) == 10, f"Expected 10 tactile bodies, got {len(tactile_body_names)}"

    # Hold exact zero pose for camera alignment rendering (xyzw identity = [0, 0, 0, 1])
    zero_target = torch.zeros((1, len(joint_names)), device=sim.device, dtype=torch.float32)
    root_pose = torch.tensor([[0.0, 0.0, 0.793, 0.0, 0.0, 0.0, 1.0]], device=sim.device, dtype=torch.float32)
    root_vel = torch.zeros((1, 6), device=sim.device, dtype=torch.float32)

    robot.write_joint_position_to_sim_index(position=zero_target)
    robot.write_joint_velocity_to_sim_index(velocity=zero_target)
    for _ in range(20):
        pin_robot_root(robot, root_pose, root_vel)
        robot.set_joint_position_target_index(target=zero_target)
        scene.write_data_to_sim()
        sim.step(render=True)
        scene.update(sim_cfg.dt)

    # Render 2x2 grid matching mujoco_ref_views.png
    img_head = to_bgr_labeled(scene["head_camera"].data.output["rgb"], "IsaacSim: head_camera")
    img_lw = to_bgr_labeled(scene["left_wrist_camera"].data.output["rgb"], "IsaacSim: left_wrist_camera")
    img_rw = to_bgr_labeled(scene["right_wrist_camera"].data.output["rgb"], "IsaacSim: right_wrist_camera")
    img_3p = to_bgr_labeled(scene["third_person_camera"].data.output["rgb"], "IsaacSim: 3rd-person")
    grid = np.vstack([np.hstack([img_head, img_lw]), np.hstack([img_rw, img_3p])])
    out_dir = "/home/daji/users/xuyan/my_project/G1/OpenHLM/src/isaac_sim4OpenHLM/outputs"
    os.makedirs(out_dir, exist_ok=True)
    cam_img_path = os.path.join(out_dir, "phase2_isaac_views.png")
    cv2.imwrite(cam_img_path, grid)
    print(f"Saved 3-camera + 3rd-person render: {cam_img_path}")

    # === [TEST B] Verify 6-channel hand control + 10 PhysxMimicJointAPI ratios ===
    print("=== [TEST B] Testing Revo2 6-channel fist closure & 10 mimic distal ratios ===")
    # Use moderate targets below distal saturation so every distal joint stays strictly inside its range!
    # Distal ranges: thumb <= 1.152 (1.152/1.0945 = 1.052), index..pinky <= 1.693 (1.693/1.271 = 1.332)
    # So [0.75, 0.85, 1.05, 1.05, 1.05, 1.05] cleanly exercises all 10 mimic ratios without hitting distal hard stops!
    fist_6 = [0.75, 0.85, 1.05, 1.05, 1.05, 1.05]
    target = torch.zeros((1, len(joint_names)), device=sim.device, dtype=torch.float32)
    for k, val in zip(LEFT_HAND_ACTIVE_JOINTS_6, fist_6):
        target[0, j_idx[k]] = val
    for k, val in zip(RIGHT_HAND_ACTIVE_JOINTS_6, fist_6):
        target[0, j_idx[k]] = val

    for _ in range(240):
        pin_robot_root(robot, root_pose, root_vel)
        robot.set_joint_position_target_index(target=target)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(sim_cfg.dt)
    sim.render()
    scene.update(sim_cfg.dt)

    q = to_torch(robot.data.joint_pos)[0].detach().cpu().numpy()
    print("Fist pose active joint tracking:")
    for hand_label, jlist in [("LEFT", LEFT_HAND_ACTIVE_JOINTS_6), ("RIGHT", RIGHT_HAND_ACTIVE_JOINTS_6)]:
        vals = ", ".join(f"{q[j_idx[n]]:.3f}" for n in jlist)
        print(f"  {hand_label:5s} active q (target {fist_6}): [{vals}]")

    print("Mimic joint ratio verification (measured distal / proximal vs target):")
    mimic_ok = True
    for distal_name, (prox_name, ratio) in HAND_MIMIC_RATIOS.items():
        qp = float(q[j_idx[prox_name]])
        qd = float(q[j_idx[distal_name]])
        meas_ratio = qd / qp if abs(qp) > 1e-4 else float("nan")
        err = abs(meas_ratio - ratio)
        status = "OK" if err < 0.08 else "MISMATCH"
        if status != "OK":
            mimic_ok = False
        print(f"  {distal_name:28s}: prox={qp:+.3f}, dist={qd:+.3f}, ratio={meas_ratio:+.3f} (target +{ratio:.4f}) [{status}]")

    img_lw_fist = to_bgr_labeled(scene["left_wrist_camera"].data.output["rgb"], "IsaacSim FIST: left_wrist")
    img_rw_fist = to_bgr_labeled(scene["right_wrist_camera"].data.output["rgb"], "IsaacSim FIST: right_wrist")

    # === [TEST C] Verify 10-fingertip ContactSensor tactile forces ===
    print("=== [TEST C] Testing 10-fingertip ContactSensor tactile response ===")
    for _ in range(120):
        pin_robot_root(robot, root_pose, root_vel)
        robot.set_joint_position_target_index(target=zero_target)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(sim_cfg.dt)
    f_open = to_torch(tactile.data.net_forces_w)[0].norm(dim=-1).detach().cpu().numpy()
    print(f"  Open-hand tactile forces max (N): {f_open.max():.4f}")

    # Compute right palm grasp pocket from link world positions (body_link_pos_w)
    body_pos = to_torch(robot.data.body_link_pos_w)[0].detach().cpu().numpy()
    r_base_pos = body_pos[b_idx["right_base_link"]]
    r_mid_prox = body_pos[b_idx["right_middle_proximal_link"]]
    r_mid_dist = body_pos[b_idx["right_middle_distal_link"]]
    r_thumb_dist = body_pos[b_idx["right_thumb_distal_link"]]
    r_index_dist = body_pos[b_idx["right_index_distal_link"]]
    r_pinky_dist = body_pos[b_idx["right_pinky_distal_link"]]
    print(f"  Right hand geometry: base={r_base_pos.round(4)}, mid_prox={r_mid_prox.round(4)}, mid_dist={r_mid_dist.round(4)}")
    print(f"                       thumb_dist={r_thumb_dist.round(4)}, index_dist={r_index_dist.round(4)}, pinky_dist={r_pinky_dist.round(4)}")

    # Place vertical cylinder squarely inside the right palm grasp pocket so all 5 fingertips press steadily
    palm_z = 0.5 * (r_index_dist[2] + r_pinky_dist[2]) + 0.010
    cyl_pos = np.array([
        r_mid_prox[0] + 0.004,
        r_mid_prox[1] + 0.030,
        palm_z,
    ], dtype=np.float32)
    # xyzw identity keeps cylinder axis along world Z (vertical bar gripped by all 4 fingers + thumb)
    cyl_pose = torch.tensor([[cyl_pos[0], cyl_pos[1], cyl_pos[2], 0.0, 0.0, 0.0, 1.0]], device=sim.device, dtype=torch.float32)
    cyl.write_root_pose_to_sim_index(root_pose=cyl_pose)
    print(f"  Placed vertical test cylinder at {cyl_pos.round(4)}")

    # Close right hand strongly onto the cylinder (all 5 fingers opposing cylinder)
    grasp_6 = [1.02, 0.95, 1.35, 1.35, 1.35, 1.35]
    target_grasp = torch.zeros((1, len(joint_names)), device=sim.device, dtype=torch.float32)
    for k, val in zip(RIGHT_HAND_ACTIVE_JOINTS_6, grasp_6):
        target_grasp[0, j_idx[k]] = val
    peak_forces = np.zeros(len(tactile_body_names), dtype=np.float32)
    steady_forces = np.zeros(len(tactile_body_names), dtype=np.float32)
    for step_i in range(200):
        pin_robot_root(robot, root_pose, root_vel)
        cyl.write_root_pose_to_sim_index(root_pose=cyl_pose)
        robot.set_joint_position_target_index(target=target_grasp)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(sim_cfg.dt)
        fn = to_torch(tactile.data.net_forces_w)[0].norm(dim=-1).detach().cpu().numpy()
        peak_forces = np.maximum(peak_forces, fn)
        if step_i >= 160:
            steady_forces += fn / 40.0
    sim.render()
    scene.update(sim_cfg.dt)

    img_rw_grasp = to_bgr_labeled(scene["right_wrist_camera"].data.output["rgb"], "IsaacSim GRASP: right_wrist")
    img_head_grasp = to_bgr_labeled(scene["head_camera"].data.output["rgb"], "IsaacSim GRASP: head_cam")
    hand_grid = np.vstack([np.hstack([img_lw_fist, img_rw_fist]), np.hstack([img_head_grasp, img_rw_grasp])])
    hand_img_path = os.path.join(out_dir, "phase2_hand_grasp_views.png")
    cv2.imwrite(hand_img_path, hand_grid)
    print(f"Saved hand fist + tactile grasp render: {hand_img_path}")

    tactile_peak_map = {name: float(peak_forces[i]) for i, name in enumerate(tactile_body_names)}
    tactile_steady_map = {name: float(steady_forces[i]) for i, name in enumerate(tactile_body_names)}
    ordered_peak_10 = np.array([tactile_peak_map[n] for n in TACTILE_LINK_NAMES_10], dtype=np.float32)
    ordered_steady_10 = np.array([tactile_steady_map[n] for n in TACTILE_LINK_NAMES_10], dtype=np.float32)
    print("  Tactile forces (N) in canonical 10-finger order [peak | steady-avg]:")
    for n, pk, st in zip(TACTILE_LINK_NAMES_10, ordered_peak_10, ordered_steady_10):
        print(f"    {n:26s}: peak={pk:7.4f} N | steady={st:7.4f} N")

    # === [TEST D] Verify 44-D Action / 44-D & 54-D (toggleable tactile) VLA Codec ===
    print("=== [TEST D] Verifying unified 44-D / 54-D VLA state-action codec ===")
    q_now = to_torch(robot.data.joint_pos)[0].detach().cpu().numpy()
    body_29 = np.array([q_now[j_idx[n]] for n in BODY_JOINT_NAMES_29], dtype=np.float32)
    lh_6 = np.array([q_now[j_idx[n]] for n in LEFT_HAND_ACTIVE_JOINTS_6], dtype=np.float32)
    rh_6 = np.array([q_now[j_idx[n]] for n in RIGHT_HAND_ACTIVE_JOINTS_6], dtype=np.float32)
    root_3 = np.zeros(3, dtype=np.float32)

    state_44 = pack_vla_state(body_29, lh_6, rh_6, root_3, ordered_peak_10, G1EduU8VLAInterfaceCfg(include_tactile=False))
    state_54 = pack_vla_state(body_29, lh_6, rh_6, root_3, ordered_peak_10, G1EduU8VLAInterfaceCfg(include_tactile=True))
    unpacked = unpack_vla_action(state_44)
    assert state_44.shape == (44,) and state_54.shape == (54,)
    assert np.allclose(unpacked["body_q_29"], body_29)
    assert np.allclose(unpacked["left_hand_q_6"], lh_6)
    assert np.allclose(unpacked["right_hand_q_6"], rh_6)
    print(f"  Codec round-trip OK! state_44={state_44.shape}, state_54={state_54.shape}, tactile_tail_max={state_54[44:].max():.4f}")
    print(
        f"=== SUMMARY: joints=51, tactile_bodies=10, mass={total_mass:.3f}kg, "
        f"mimic_ok={mimic_ok}, open_max_N={f_open.max():.4f}, "
        f"right_tactile_peak_max_N={ordered_peak_10[5:].max():.4f}, "
        f"right_tactile_steady_max_N={ordered_steady_10[5:].max():.4f} ==="
    )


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
