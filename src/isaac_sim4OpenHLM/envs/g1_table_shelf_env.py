"""Isaac Lab Table + Bottle + Plate + Supermarket Shelf Evaluation Environment
for Dual-Action-Expert VLA (Body 34D + Hand 12D) + 50 Hz SONIC Whole-Body Control.

Upstream (Isaac Sim -> Dual-Expert VLA 46-D Observation):
  - 3 calibrated RGB cameras: head_camera, left_wrist_camera, right_wrist_camera
  - 46-D state layout:
      [0:7]   left_arm (7, rad)
      [7]     left_grasp_open_proxy (1, [0,1], 1=open, 0=closed; computed from 5 flexion channels)
      [8:15]  right_arm (7, rad)
      [15]    right_grasp_open_proxy (1, [0,1], 1=open, 0=closed)
      [16:22] left_leg (6, rad)
      [22:28] right_leg (6, rad)
      [28:31] waist (3, rad: yaw, roll, pitch)
      [31:34] root (3: roll [rad], pitch [rad], yaw_vel [rad/s])
      [34:40] left_hand (6, Stark normalized [0=open, 1=closed] -> Hand Action Expert)
      [40:46] right_hand (6, Stark normalized [0=open, 1=closed] -> Hand Action Expert)

Downstream (Dual-Expert VLA 46-D Action [H, 46] -> Strictly Split Two-Branch Control):
  1. Body Action Expert (`actions[:, 0:34]`):
       - Explicitly DISCARDS grasp proxies at indices 7 & 15.
       - Extracts 29-DoF body joints + 3-D root [roll, pitch, yaw_vel] -> 30 Hz->50 Hz
         -> `SonicWholeBodyController` (`sonic_release`, mode_id=0 "g1") -> 29-DoF body PD targets.
  2. Hand Action Expert (`actions[:, 34:46]`):
       - Bypasses SONIC completely.
       - Extracts 12-D Stark normalized finger targets [0, 1] -> 30 Hz->50 Hz
         -> `Revo2DirectHandDriver` (* REVO2_UPPER_LIMITS_RAD) -> 12 Revo2 active finger actuators.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from scipy.spatial.transform import Rotation as ScipyRotation

from isaac_sim4OpenHLM.config.g1_edu_u8_revo2_cfg import (
    BODY_JOINT_NAMES_29,
    G1_EDU_U8_REVO2_CFG,
    HAND_MIMIC_RATIOS,
    LEFT_HAND_ACTIVE_JOINTS_6,
    RIGHT_HAND_ACTIVE_JOINTS_6,
    SONIC_DEFAULT_ANGLES_29,
    TACTILE_LINK_NAMES_10,
    make_camera_cfgs,
    make_tactile_sensor_cfg,
)
from isaac_sim4OpenHLM.controllers.revo2_hand_driver import (
    Revo2DirectHandDriver,
    revo2_rad_to_stark_norm_12,
)
from isaac_sim4OpenHLM.controllers.sonic_wbc import (
    SonicWBCConfig,
    SonicWholeBodyController,
    quat_yaw,
    xyzw_to_wxyz,
)

HOME_SCENE_USD = Path(__file__).resolve().parents[1] / "assets" / "humanoid_scene" / "home" / "home.usda"

# Exact mirror of openpi.policies.brainco_layout (verified bit-exact in test_vla_sonic_alignment.py)
FLEX_CHANNEL_IDXS = (0, 2, 3, 4, 5)
FLEX_WEIGHTS = np.array([0.25, 0.25, 0.20, 0.15, 0.15], dtype=np.float32)


def grasp_open_ratio_5finger(hand6_norm: np.ndarray, low: float = 0.0, high: float = 0.8) -> np.ndarray:
    """Compute OpenHLM-aligned grasp openness proxy in [0, 1] (1=open, 0=closed), excluding thumb_lat."""
    arr = np.asarray(hand6_norm, dtype=np.float32)
    flex = arr[..., list(FLEX_CHANNEL_IDXS)]
    denom = max(float(high) - float(low), 1e-6)
    c = np.clip((flex - float(low)) / denom, 0.0, 1.0)
    closure = np.sum(c * FLEX_WEIGHTS, axis=-1)
    return np.clip(1.0 - closure, 0.0, 1.0).astype(np.float32)


def pack_dual46_state(
    body_q_hw_29: np.ndarray,
    hand_norm_12: np.ndarray,
    root_rpy_yawvel_3: np.ndarray,
    *,
    hand_low: float = 0.0,
    hand_high: float = 0.8,
) -> np.ndarray:
    """Pack MuJoCo-order 29D body joints, 12D Stark normalized hands [0,1], and 3D root into canonical 46-D state."""
    b = np.asarray(body_q_hw_29, dtype=np.float32).reshape(29)
    h12 = np.clip(np.asarray(hand_norm_12, dtype=np.float32).reshape(12), 0.0, 1.0)
    root = np.asarray(root_rpy_yawvel_3, dtype=np.float32).reshape(3)
    lh, rh = h12[:6], h12[6:12]
    gl = grasp_open_ratio_5finger(lh, low=hand_low, high=hand_high).reshape(1)
    gr = grasp_open_ratio_5finger(rh, low=hand_low, high=hand_high).reshape(1)
    return np.concatenate(
        [
            b[15:22],  # 0:7   left_arm
            gl,        # 7     left_grasp_proxy (for VLM/Body only)
            b[22:29],  # 8:15  right_arm
            gr,        # 15    right_grasp_proxy (for VLM/Body only)
            b[0:6],    # 16:22 left_leg
            b[6:12],   # 22:28 right_leg
            b[12:15],  # 28:31 waist
            root,      # 31:34 root [roll, pitch, yaw_vel]
            lh,        # 34:40 left_hand (Stark [0,1] -> Hand Action Expert)
            rh,        # 40:46 right_hand (Stark [0,1] -> Hand Action Expert)
        ],
        axis=-1,
    ).astype(np.float32)


def split_dual46_action_chunk(action_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split [H, 46] Dual-Action-Expert output into strict two-branch downstream targets:
      - body_q_hw_seq_29: [H, 29] MuJoCo order (left_leg, right_leg, waist, left_arm, right_arm) from Body Expert
      - root_rpy_yawvel_3: [H, 3] [roll, pitch, yaw_vel] from Body Expert
      - hand_norm_seq_12: [H, 12] Stark normalized [0, 1] from Hand Action Expert (`actions[:, 34:46]`)
    Indices 7 & 15 (Body grasp proxies) are strictly discarded and never touch Revo2 hands.
    """
    a = np.asarray(action_chunk, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[-1] < 46:
        raise ValueError(f"Expected 46-D Dual-Expert action chunk, got shape {a.shape}")
    body_q_hw = np.concatenate(
        [
            a[:, 16:22],  # left_leg (6)
            a[:, 22:28],  # right_leg (6)
            a[:, 28:31],  # waist (3)
            a[:, 0:7],    # left_arm (7)
            a[:, 8:15],   # right_arm (7)
        ],
        axis=-1,
    )
    root_3 = a[:, 31:34].copy()
    hand_norm_12 = np.clip(a[:, 34:46], 0.0, 1.0)
    return body_q_hw, root_3, hand_norm_12


def compute_lookat_quat_opengl_xyzw(
    eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])
) -> tuple[float, float, float, float]:
    """Return quaternion (x, y, z, w) for an OpenGL camera (+X right, +Y up, -Z forward)."""
    f = target - eye
    f = f / np.linalg.norm(f)
    r = np.cross(f, up)
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    rot_m = np.stack([r, u, -f], axis=1)
    x, y, z, w = ScipyRotation.from_matrix(rot_m).as_quat()
    return (float(x), float(y), float(z), float(w))


def _to_torch(x):
    return x.torch if hasattr(x, "torch") else x


@dataclass
class G1TableShelfEvalCfg:
    scene_preset: Literal["tabletop_reach", "loco_walk_up"] = "tabletop_reach"
    policy_variant: str = "release"
    use_gpu_sonic: bool = True
    load_planner: bool = False
    physics_dt: float = 1.0 / 200.0
    decimation: int = 4  # 200 Hz / 4 = 50 Hz SONIC & Revo2 control
    vla_fps: float = 30.0
    cam_width: int = 480
    cam_height: int = 360
    randomize_objects: bool = False
    seed: int = 42
    device: str = "cuda:0"


class G1TableShelfEvalEnv:
    """Isaac Lab evaluation environment aligning 46-D Dual-Expert VLA with 50 Hz SONIC + Revo2."""

    TABLE_TOP_Z = 0.755
    SHELF_MID_TIER_Z = 0.76

    def __init__(self, cfg: G1TableShelfEvalCfg | None = None):
        # Deferred Isaac Lab imports (must occur after AppLauncher)
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import CameraCfg, ContactSensorCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaaclab.utils.configclass import configclass

        self._torch = torch
        self.cfg = cfg or G1TableShelfEvalCfg()
        self.control_dt = self.cfg.physics_dt * self.cfg.decimation
        self._rng = np.random.default_rng(self.cfg.seed)

        # Copied ACELab home room + spacious L-shaped warm oak table & dark 3-tier supermarket shelf:
        #   - Room floor/walls/ceiling: x,y in [-2.5, +2.5], z in [0, 3.0]
        #   - Horizontal warm-oak Table: x in [+0.43, +1.13] (0.70m deep), y in [-0.576, +0.576] (1.15m wide), top z = 0.755 m
        #   - Plate (red_plate):         (+0.62, +0.12, 0.757)  [center-left of tabletop]
        #   - Bottle (bottledWater):     (+0.62, -0.14, 0.741)  [center-right of tabletop]
        #   - SupermarketShelf (3-tier): (+0.08, +1.18, 0.0), yaw=+78 deg (nearly perpendicular L-angle; turning left ~90 deg faces open shelf)
        robot_start_x = 0.0 if self.cfg.scene_preset == "tabletop_reach" else -0.65
        self.robot_init_pos = np.array([robot_start_x, 0.0, 0.76], dtype=np.float64)

        self.plate_default_pos = np.array([0.62, 0.16, 0.741], dtype=np.float64)
        self.bottle_default_pos = np.array([0.60, -0.18, 0.741], dtype=np.float64)
        self.shelf_mid_center = np.array([0.08, 1.18, self.SHELF_MID_TIER_Z], dtype=np.float64)

        robot_cfg = G1_EDU_U8_REVO2_CFG.copy()
        robot_cfg.prim_path = "{ENV_REGEX_NS}/Robot"
        robot_cfg.init_state.pos = tuple(self.robot_init_pos.tolist())

        cam_cfgs = make_camera_cfgs(width=self.cfg.cam_width, height=self.cfg.cam_height)
        # Place 3rd-person overview camera inside the 5m x 5m x 3m home room, framing Robot + Horizontal Oak Table + L-angled Shelf
        eye_3p = np.array([2.05, -1.95, 1.85])
        target_3p = np.array([0.15, 0.30, 0.75])

        @configclass
        class _EvalSceneCfg(InteractiveSceneCfg):
            home_scene = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/HomeScene",
                spawn=sim_utils.UsdFileCfg(usd_path=str(HOME_SCENE_USD)),
            )
            robot: ArticulationCfg = robot_cfg

            # Bind directly to the existing RigidBody prims inside home.usda (no duplicate spawning)
            plate = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/HomeScene/SceneAssets/red_plate",
                spawn=None,
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(self.plate_default_pos.tolist())),
            )
            bottle = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/HomeScene/Bottle",
                spawn=None,
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(self.bottle_default_pos.tolist())),
            )

            head_camera: CameraCfg = cam_cfgs["head_camera"]
            left_wrist_camera: CameraCfg = cam_cfgs["left_wrist_camera"]
            right_wrist_camera: CameraCfg = cam_cfgs["right_wrist_camera"]
            third_person_camera: CameraCfg = CameraCfg(
                prim_path="{ENV_REGEX_NS}/ThirdPersonCam",
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=17.5,
                    horizontal_aperture=32.0,
                    vertical_aperture=24.0,
                    clipping_range=(0.05, 50.0),
                ),
                width=640,
                height=480,
                data_types=["rgb"],
                offset=CameraCfg.OffsetCfg(
                    pos=tuple(eye_3p.tolist()),
                    rot=compute_lookat_quat_opengl_xyzw(eye_3p, target_3p),
                    convention="opengl",
                ),
            )
            tactile_sensor: ContactSensorCfg = make_tactile_sensor_cfg()

        sim_cfg = SimulationCfg(
            dt=self.cfg.physics_dt,
            render_interval=self.cfg.decimation,
            device=self.cfg.device,
        )
        self.sim = SimulationContext(sim_cfg)
        self.scene = InteractiveScene(_EvalSceneCfg(num_envs=1, env_spacing=5.0))
        self.sim.reset()

        self.robot = self.scene["robot"]
        self.bottle = self.scene["bottle"]
        self.plate = self.scene["plate"]
        self.tactile = self.scene["tactile_sensor"]

        self.joint_names = list(self.robot.joint_names)
        self.j_idx = {n: i for i, n in enumerate(self.joint_names)}
        self.body_sim_idx = np.array([self.j_idx[n] for n in BODY_JOINT_NAMES_29], dtype=np.int64)
        self.lh_sim_idx = np.array([self.j_idx[n] for n in LEFT_HAND_ACTIVE_JOINTS_6], dtype=np.int64)
        self.rh_sim_idx = np.array([self.j_idx[n] for n in RIGHT_HAND_ACTIVE_JOINTS_6], dtype=np.int64)

        tactile_names = list(self.tactile.body_names)
        self.tactile_reorder = np.array([tactile_names.index(n) for n in TACTILE_LINK_NAMES_10], dtype=np.int64)

        # Downstream Branch 1: SONIC 50 Hz Whole-Body Controller (Body Expert 29D + 3D root ONLY)
        wbc_cfg = SonicWBCConfig(
            policy_variant=self.cfg.policy_variant,
            deploy_root="auto",
            use_gpu=self.cfg.use_gpu_sonic,
            load_planner=self.cfg.load_planner,
            planner_use_gpu=self.cfg.use_gpu_sonic,
            control_dt=self.control_dt,
        )
        self.wbc = SonicWholeBodyController(wbc_cfg)
        # Downstream Branch 2: Direct BrainCo Revo2 12-DoF Hand Driver (Hand Action Expert ONLY)
        self.hand_driver = Revo2DirectHandDriver(control_hz=1.0 / self.control_dt)

        self._cmd_tensor = torch.zeros((1, len(self.joint_names)), device=self.sim.device, dtype=torch.float32)
        self._prev_obs_yaw: float | None = None
        self._last_obs_tick: int = 0
        self.sonic_tick: int = 0
        self._bottle_init_pos = self.bottle_default_pos.copy()
        # Cache default bottle mass/inertia/material for reproducible Contact-Challenge resets
        try:
            self._bottle_default_mass = _to_torch(self.bottle.data.body_mass).clone()
            self._bottle_default_inertia = _to_torch(self.bottle.data.body_inertia).clone()
        except Exception:
            self._bottle_default_mass = None
            self._bottle_default_inertia = None
        try:
            import warp as wp
            self._bottle_default_material = wp.to_torch(self.bottle.root_view.get_material_properties()).clone()
        except Exception:
            self._bottle_default_material = None
        self._active_bottle_friction: float = 0.70
        self._active_bottle_mass_kg: float = float(self._bottle_default_mass[0, 0].item()) if self._bottle_default_mass is not None else 0.20

    def _read_raw_state(self) -> dict[str, Any]:
        root_pos = _to_torch(self.robot.data.root_pos_w)[0].detach().cpu().numpy().astype(np.float64)
        root_quat_xyzw = _to_torch(self.robot.data.root_quat_w)[0].detach().cpu().numpy().astype(np.float64)
        root_quat_wxyz = xyzw_to_wxyz(root_quat_xyzw)
        root_lin_vel_w = _to_torch(self.robot.data.root_lin_vel_w)[0].detach().cpu().numpy().astype(np.float64)
        root_ang_vel_b = _to_torch(self.robot.data.root_ang_vel_b)[0].detach().cpu().numpy().astype(np.float64)

        q_all = _to_torch(self.robot.data.joint_pos)[0].detach().cpu().numpy().astype(np.float64)
        dq_all = _to_torch(self.robot.data.joint_vel)[0].detach().cpu().numpy().astype(np.float64)

        body_q_hw = q_all[self.body_sim_idx]
        body_dq_hw = dq_all[self.body_sim_idx]
        lh_rad_6 = q_all[self.lh_sim_idx]
        rh_rad_6 = q_all[self.rh_sim_idx]
        hand_norm_12 = revo2_rad_to_stark_norm_12(lh_rad_6, rh_rad_6)

        tactile_raw = _to_torch(self.tactile.data.net_forces_w)[0].norm(dim=-1).detach().cpu().numpy()
        tactile_10 = tactile_raw[self.tactile_reorder].astype(np.float32)

        bottle_pos = _to_torch(self.bottle.data.root_pos_w)[0].detach().cpu().numpy().astype(np.float64)
        bottle_quat_xyzw = _to_torch(self.bottle.data.root_quat_w)[0].detach().cpu().numpy().astype(np.float64)
        bottle_quat_wxyz = xyzw_to_wxyz(bottle_quat_xyzw)
        bottle_lin_vel_w = _to_torch(self.bottle.data.root_lin_vel_w)[0].detach().cpu().numpy().astype(np.float64)
        plate_pos = _to_torch(self.plate.data.root_pos_w)[0].detach().cpu().numpy().astype(np.float64)
        plate_quat_xyzw = _to_torch(self.plate.data.root_quat_w)[0].detach().cpu().numpy().astype(np.float64)
        plate_quat_wxyz = xyzw_to_wxyz(plate_quat_xyzw)
        plate_lin_vel_w = _to_torch(self.plate.data.root_lin_vel_w)[0].detach().cpu().numpy().astype(np.float64)

        qx, qy, qz, qw = root_quat_xyzw
        up_z = float(1.0 - 2.0 * (qx * qx + qy * qy))
        roll, pitch, yaw = ScipyRotation.from_quat(root_quat_xyzw).as_euler("xyz", degrees=False)

        out_dict = {
            "root_pos": root_pos,
            "root_quat_xyzw": root_quat_xyzw,
            "root_quat_wxyz": root_quat_wxyz,
            "root_lin_vel_w": root_lin_vel_w,
            "root_ang_vel_b": root_ang_vel_b,
            "roll": float(roll),
            "pitch": float(pitch),
            "yaw": float(yaw),
            "up_z": up_z,
            "body_q_hw": body_q_hw,
            "body_dq_hw": body_dq_hw,
            "lh_rad_6": lh_rad_6,
            "rh_rad_6": rh_rad_6,
            "hand_norm_12": hand_norm_12,
            "q_all": q_all,
            "tactile_10": tactile_10,
            "bottle_pos": bottle_pos,
            "bottle_quat_xyzw": bottle_quat_xyzw,
            "bottle_quat_wxyz": bottle_quat_wxyz,
            "bottle_lin_vel_w": bottle_lin_vel_w,
            "plate_pos": plate_pos,
            "plate_quat_xyzw": plate_quat_xyzw,
            "plate_quat_wxyz": plate_quat_wxyz,
            "plate_lin_vel_w": plate_lin_vel_w,
        }
        return out_dict

    def _read_camera_rgb(self, cam_key: str) -> np.ndarray:
        t = _to_torch(self.scene[cam_key].data.output["rgb"])
        img = t[0, :, :, :3].detach().cpu().numpy()
        if img.dtype != np.uint8:
            img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img)

    def _apply_targets_and_step_physics(
        self, body_q_target_hw_29: np.ndarray, lh_rad_6: np.ndarray, rh_rad_6: np.ndarray, *, render: bool = True
    ) -> None:
        torch = self._torch
        self._cmd_tensor.zero_()
        self._cmd_tensor[0, self.body_sim_idx] = torch.as_tensor(
            body_q_target_hw_29, device=self.sim.device, dtype=torch.float32
        )
        self._cmd_tensor[0, self.lh_sim_idx] = torch.as_tensor(
            lh_rad_6, device=self.sim.device, dtype=torch.float32
        )
        self._cmd_tensor[0, self.rh_sim_idx] = torch.as_tensor(
            rh_rad_6, device=self.sim.device, dtype=torch.float32
        )
        self.robot.set_joint_position_target_index(target=self._cmd_tensor)
        self.scene.write_data_to_sim()

        for sub in range(self.cfg.decimation):
            do_render = render and (sub == self.cfg.decimation - 1)
            self.sim.step(render=do_render)
            self.scene.update(self.cfg.physics_dt)

        self.sonic_tick += 1

    def reset(
        self,
        settle_ticks: int = 50,
        reset_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Reset robot & objects (with optional per-episode XY+yaw overrides), then settle under 50 Hz SONIC."""
        torch = self._torch
        ov = reset_overrides or {}
        self.scene.reset()

        def _yaw_to_quat_xyzw(yaw_rad: float) -> list[float]:
            h = 0.5 * float(yaw_rad)
            return [0.0, 0.0, math.sin(h), math.cos(h)]

        # Reset robot root pose & SONIC default standing joints
        r_pos = self.robot_init_pos.copy()
        r_yaw = 0.0
        if "robot_xy_yaw" in ov:
            r_pos[0], r_pos[1], r_yaw = [float(v) for v in ov["robot_xy_yaw"]]
        root_state = _to_torch(self.robot.data.default_root_state).clone()
        root_state[0, 0:3] = torch.tensor(r_pos, device=self.sim.device, dtype=torch.float32)
        root_state[0, 3:7] = torch.tensor(_yaw_to_quat_xyzw(r_yaw), device=self.sim.device, dtype=torch.float32)
        root_state[0, 7:13] = 0.0
        self.robot.write_root_state_to_sim(root_state)

        init_q = torch.zeros((1, len(self.joint_names)), device=self.sim.device, dtype=torch.float32)
        init_q[0, self.body_sim_idx] = torch.tensor(SONIC_DEFAULT_ANGLES_29, device=self.sim.device, dtype=torch.float32)
        self.robot.write_joint_position_to_sim_index(position=init_q)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(init_q))
        self.robot.set_joint_position_target_index(target=init_q)

        # Reset bottle (explicit override takes precedence over mild randomize_objects)
        b_pos = self.bottle_default_pos.copy()
        b_yaw = 0.0
        if "bottle_xy_yaw" in ov:
            b_pos[0], b_pos[1], b_yaw = [float(v) for v in ov["bottle_xy_yaw"]]
        elif self.cfg.randomize_objects:
            b_pos[0] += float(self._rng.uniform(-0.04, 0.04))
            b_pos[1] += float(self._rng.uniform(-0.04, 0.04))
        self._bottle_init_pos = b_pos.copy()
        b_state = _to_torch(self.bottle.data.default_root_state).clone()
        b_state[0, 0:3] = torch.tensor(b_pos, device=self.sim.device, dtype=torch.float32)
        b_state[0, 3:7] = torch.tensor(_yaw_to_quat_xyzw(b_yaw), device=self.sim.device, dtype=torch.float32)
        b_state[0, 7:13] = 0.0
        self.bottle.write_root_state_to_sim(b_state)

        # Reset plate (with optional XY+yaw override)
        p_pos = self.plate_default_pos.copy()
        p_yaw = 0.0
        if "plate_xy_yaw" in ov:
            p_pos[0], p_pos[1], p_yaw = [float(v) for v in ov["plate_xy_yaw"]]
        p_state = _to_torch(self.plate.data.default_root_state).clone()
        p_state[0, 0:3] = torch.tensor(p_pos, device=self.sim.device, dtype=torch.float32)
        p_state[0, 3:7] = torch.tensor(_yaw_to_quat_xyzw(p_yaw), device=self.sim.device, dtype=torch.float32)
        p_state[0, 7:13] = 0.0
        self.plate.write_root_state_to_sim(p_state)
        self.scene.write_data_to_sim()

        # Brief physics settle onto ground & tabletop
        for _ in range(8):
            self.sim.step(render=False)
            self.scene.update(self.cfg.physics_dt)
        self.sim.render()
        self.scene.update(self.cfg.physics_dt)

        st0 = self._read_raw_state()
        self.wbc.reset(st0["root_quat_wxyz"], st0["root_ang_vel_b"], st0["body_q_hw"], st0["body_dq_hw"])
        self._wbc_init_yaw = float(quat_yaw(self.wbc.init_base_quat))
        self.hand_driver.reset(np.zeros(12, dtype=np.float64))
        self.sonic_tick = 0
        self._prev_obs_yaw = st0["yaw"]
        self._last_obs_tick = 0

        # Hold default standing pose cleanly under 50 Hz SONIC control before task starts.
        # Only enter stream_mode via set_body_chunk_32 when planner is disabled (VLA eval mode);
        # when planner is enabled (expert collection), stay in planner IDLE mode!
        if self.wbc.planner is None:
            hold_body = np.tile(SONIC_DEFAULT_ANGLES_29.reshape(1, 29), (max(2, settle_ticks), 1))
            hold_root = np.zeros((max(2, settle_ticks), 3), dtype=np.float64)
            self.wbc.set_body_chunk_32(hold_body, hold_root, chunk_fps=50.0, blend_frames=0)
        for i in range(settle_ticks):
            st = self._read_raw_state()
            out = self.wbc.step(st["root_quat_wxyz"], st["root_ang_vel_b"], st["body_q_hw"], st["body_dq_hw"])
            lh_rad, rh_rad, _ = self.hand_driver.step_50hz()
            self._apply_targets_and_step_physics(
                out["body_q_target_hw_29"], lh_rad, rh_rad, render=(i == settle_ticks - 1)
            )

        st_post = self._read_raw_state()
        self._prev_obs_yaw = st_post["yaw"]
        self._last_obs_tick = self.sonic_tick
        return self.get_vla_observation()

    def get_vla_observation(self, include_third_person: bool = True) -> dict[str, Any]:
        """Read 3 RGB cameras + exact 46-D Dual-Expert observation state + scene metrics."""
        st = self._read_raw_state()
        dt_ticks = max(1, self.sonic_tick - self._last_obs_tick)
        dt_s = dt_ticks * self.control_dt
        if self._prev_obs_yaw is None or self.sonic_tick == self._last_obs_tick:
            yaw_vel = 0.0
        else:
            dyaw = st["yaw"] - self._prev_obs_yaw
            dyaw = (dyaw + math.pi) % (2.0 * math.pi) - math.pi
            yaw_vel = float(dyaw / dt_s)
        self._prev_obs_yaw = st["yaw"]
        self._last_obs_tick = self.sonic_tick

        root_3 = np.array([st["roll"], st["pitch"], yaw_vel], dtype=np.float32)
        state_46 = pack_dual46_state(st["body_q_hw"], st["hand_norm_12"], root_3)

        bottle_xy_plate = float(np.linalg.norm(st["bottle_pos"][:2] - st["plate_pos"][:2]))
        bottle_xy_shelf = float(np.linalg.norm(st["bottle_pos"][:2] - self.shelf_mid_center[:2]))
        bottle_lift_z = float(st["bottle_pos"][2] - self._bottle_init_pos[2])

        obs = {
            "head_image_left": self._read_camera_rgb("head_camera"),
            "left_wrist_image": self._read_camera_rgb("left_wrist_camera"),
            "right_wrist_image": self._read_camera_rgb("right_wrist_camera"),
            "state": state_46,
            "metrics": {
                "sonic_tick": self.sonic_tick,
                "sim_time_s": self.sonic_tick * self.control_dt,
                "pelvis_pos": st["root_pos"].tolist(),
                "up_z": st["up_z"],
                "yaw_deg": math.degrees(st["yaw"]),
                "bottle_pos": st["bottle_pos"].tolist(),
                "plate_pos": st["plate_pos"].tolist(),
                "bottle_lift_m": bottle_lift_z,
                "bottle_to_plate_xy_m": bottle_xy_plate,
                "bottle_to_shelf_xy_m": bottle_xy_shelf,
                "hand_norm_12": st["hand_norm_12"].tolist(),
                "tactile_max_n": float(np.max(st["tactile_10"])),
                "tactile_sum_n": float(np.sum(st["tactile_10"])),
                "fallen": bool(st["up_z"] < 0.55 or st["root_pos"][2] < 0.45),
            },
        }
        if include_third_person:
            obs["third_person_image"] = self._read_camera_rgb("third_person_camera")
        return obs

    def step_vla_chunk(
        self,
        action_chunk_46: np.ndarray,
        *,
        open_loop_sonic_ticks: int = 25,
        chunk_fps: float = 30.0,
        blend_frames: int = 5,
        render_every: int = 2,
        on_tick: Callable[[int, dict[str, Any], dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Execute one 30 Hz Dual-Expert VLA action chunk [H, 46] over `open_loop_sonic_ticks` 50 Hz steps.

        Strict two-branch downstream split:
          - Body Action Expert (`action_chunk_46[:, 0:34]`, discarding idx 7 & 15) -> SONIC 50 Hz (`sonic_release`)
          - Hand Action Expert (`action_chunk_46[:, 34:46]`) -> `Revo2DirectHandDriver` 50 Hz direct actuators
        """
        body_q_hw_30, root_30, hand_norm_30 = split_dual46_action_chunk(action_chunk_46)

        # Branch 1: Body Expert -> SONIC 50 Hz whole-body motion stream
        self.wbc.set_body_chunk_32(
            body_q_hw_30,
            root_30,
            chunk_fps=chunk_fps,
            blend_frames=blend_frames,
        )
        # Branch 2: Hand Action Expert -> Revo2 12-DoF direct hand driver (bypasses SONIC)
        self.hand_driver.set_hand_chunk_12(
            hand_norm_30,
            chunk_fps=chunk_fps,
            blend_frames=blend_frames,
        )

        sonic_ms_list: list[float] = []
        fell = False
        for k in range(open_loop_sonic_ticks):
            st = self._read_raw_state()
            wbc_out = self.wbc.step(
                st["root_quat_wxyz"],
                st["root_ang_vel_b"],
                st["body_q_hw"],
                st["body_dq_hw"],
            )
            lh_rad_6, rh_rad_6, hand_target_norm_12 = self.hand_driver.step_50hz()
            sonic_ms_list.append(float(wbc_out["timing_ms"]["total_ms"]))

            next_tick = self.sonic_tick + 1
            do_render = (k == open_loop_sonic_ticks - 1) or (render_every > 0 and (next_tick % render_every == 0))
            self._apply_targets_and_step_physics(
                wbc_out["body_q_target_hw_29"],
                lh_rad_6,
                rh_rad_6,
                render=do_render,
            )

            st_after = self._read_raw_state()
            if st_after["up_z"] < 0.55 or st_after["root_pos"][2] < 0.45:
                fell = True
            if on_tick is not None and do_render:
                step_info = {
                    "sonic_ms": float(wbc_out["timing_ms"]["total_ms"]),
                    "hand_target_norm_12": hand_target_norm_12,
                    "fallen": fell,
                }
                on_tick(self.sonic_tick, st_after, step_info)
            if fell:
                break

        obs = self.get_vla_observation(include_third_person=True)
        obs["chunk_stats"] = {
            "sonic_ticks_executed": len(sonic_ms_list),
            "sonic_ms_mean": float(np.mean(sonic_ms_list)) if sonic_ms_list else 0.0,
            "sonic_ms_max": float(np.max(sonic_ms_list)) if sonic_ms_list else 0.0,
            "fallen": fell,
        }
        return obs

    def set_bottle_physics_challenge(
        self,
        *,
        friction: float | None = None,
        mass_kg: float | None = None,
    ) -> dict[str, float]:
        """Override bottle friction & mass for Contact-Challenge training/eval, or restore defaults when None."""
        torch = self._torch
        env_ids = torch.tensor([0], dtype=torch.int32, device=self.sim.device)
        body_ids = torch.tensor([0], dtype=torch.int32, device=self.sim.device)

        if self._bottle_default_material is not None:
            try:
                import warp as wp
                # PhysX setMaterialProperties expects CPU tensors matching get_material_properties().device
                mat_dev = self._bottle_default_material.device
                mat = self._bottle_default_material.clone()
                if friction is not None:
                    mu_s = float(friction)
                    mu_d = float(friction) * 0.85
                    mat[..., 0] = mu_s
                    mat[..., 1] = mu_d
                    self._active_bottle_friction = mu_s
                else:
                    self._active_bottle_friction = float(mat[0, 0, 0].item()) if mat.ndim == 3 else 0.70
                env_ids_mat = torch.tensor([0], dtype=torch.int32, device=mat_dev)
                self.bottle.root_view.set_material_properties(
                    wp.from_torch(mat.contiguous(), dtype=wp.float32),
                    wp.from_torch(env_ids_mat, dtype=wp.int32),
                )
            except Exception:
                pass

        if self._bottle_default_mass is not None:
            try:
                masses = self._bottle_default_mass.clone()
                if mass_kg is not None:
                    masses[0, 0] = max(0.05, float(mass_kg))
                self._active_bottle_mass_kg = float(masses[0, 0].item())
                self.bottle.set_masses_index(masses=masses[:, :1], body_ids=body_ids, env_ids=env_ids)
                if self._bottle_default_inertia is not None and hasattr(self.bottle, "set_inertias_index"):
                    ratio = masses[0, 0] / self._bottle_default_mass[0, 0].clamp_min(1e-4)
                    inertias = self._bottle_default_inertia.clone() * ratio
                    self.bottle.set_inertias_index(inertias=inertias[:, :1], body_ids=body_ids, env_ids=env_ids)
            except Exception:
                pass

        return {"friction": round(self._active_bottle_friction, 4), "mass_kg": round(self._active_bottle_mass_kg, 4)}

    def step_vla_chunk_with_tactile_policy(
        self,
        action_chunk_46: np.ndarray,
        *,
        tac_window: Any,
        policy_fn: Callable[[np.ndarray, np.ndarray, dict[str, Any]], tuple[np.ndarray, dict[str, Any]]],
        open_loop_sonic_ticks: int = 25,
        policy_stride_ticks: int = 5,
        chunk_fps: float = 30.0,
        blend_frames: int = 5,
        crush_force_limit_n: float = 0.0,
        render_every: int = 2,
        include_third_person: bool = True,
        on_tick: Callable[[int, dict[str, Any], dict[str, Any]], None] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute one VLA chunk with closed-loop 18-D (12D hand + 6D wrist) tactile residual control.

        At every 50 Hz physics tick:
          1. Updates `tac_window` (`16 x 28D`: `[F_tilde(10), q_hand(12), q_wrist(6)]`).
          2. Every `policy_stride_ticks` ticks, invokes `policy_fn(tac_win, a_ref_18, st)` to obtain
             refined 18-D target action `[a_hand_12, a_wrist_6]` (zero artificial hard clipping lock).
          3. Injects 6-D wrist offset into SONIC lookahead via `wbc.apply_wrist_residual_hw6(...)`
             and sends 12-D hand targets through Revo2's native physical limits.
        """
        from isaac_sim4OpenHLM.config.g1_edu_u8_revo2_cfg import REVO2_UPPER_LIMITS_RAD
        from isaac_sim4OpenHLM.controllers.tactile_residual_ppo import WRIST_HW_IDX_6
        from isaac_sim4OpenHLM.experts.bottle_to_plate_expert import (
            BOTTLE_CENTER_LOCAL_Z,
            PLATE_ACCEPT_RADIUS_M,
            compute_bottle_point_world,
        )

        body_q_hw_30, root_30, hand_norm_30 = split_dual46_action_chunk(action_chunk_46)
        self.wbc.set_body_chunk_32(body_q_hw_30, root_30, chunk_fps=chunk_fps, blend_frames=blend_frames)
        self.hand_driver.set_hand_chunk_12(hand_norm_30, chunk_fps=chunk_fps, blend_frames=blend_frames)

        stride = max(1, int(policy_stride_ticks))
        sonic_ms_list: list[float] = []
        step_records: list[dict[str, Any]] = []
        cur_step_rec: dict[str, Any] | None = None
        cur_a_exec_18: np.ndarray | None = None
        fell = False
        crush_any = False
        max_lift = -1.0
        max_tac_n = 0.0

        for k in range(open_loop_sonic_ticks):
            st = self._read_raw_state()
            q_wrist_6 = st["body_q_hw"][list(WRIST_HW_IDX_6)].astype(np.float32)
            tac_win_np = tac_window.push(st["tactile_10"], st["hand_norm_12"], q_wrist_6)

            a_ref_hand_12 = self.hand_driver.current_target_norm_12.astype(np.float32)
            a_ref_wrist_6 = self.wbc.get_current_ref_wrist_hw6().astype(np.float32)
            a_ref_18 = np.concatenate([a_ref_hand_12, a_ref_wrist_6], axis=0)

            if (k % stride == 0) or (cur_a_exec_18 is None):
                a_exec_18, p_meta = policy_fn(tac_win_np, a_ref_18, st)
                cur_a_exec_18 = np.asarray(a_exec_18, dtype=np.float32).reshape(18)
                cur_step_rec = {
                    "meta": p_meta,
                    "a_ref_18": a_ref_18.copy(),
                    "a_exec_18": cur_a_exec_18.copy(),
                    "lift_m": -1.0,
                    "max_tac_n": 0.0,
                    "active_fingers": 0,
                    "in_plate_now": False,
                    "fallen": False,
                    "crush_violated": False,
                }
                step_records.append(cur_step_rec)

            # Inject 6-D wrist offset relative to base VLA chunk reference
            delta_wrist_6 = cur_a_exec_18[12:18] - a_ref_wrist_6
            self.wbc.apply_wrist_residual_hw6(delta_wrist_6)

            wbc_out = self.wbc.step(
                st["root_quat_wxyz"],
                st["root_ang_vel_b"],
                st["body_q_hw"],
                st["body_dq_hw"],
            )
            # Advance hand driver cursor, then apply refined 12-D hand targets via Revo2 native limits
            _lh_ref, _rh_ref, _ = self.hand_driver.step_50hz()
            hand_cmd_norm_12 = np.clip(cur_a_exec_18[:12], 0.0, 1.0)
            lh_rad_6 = hand_cmd_norm_12[:6] * REVO2_UPPER_LIMITS_RAD
            rh_rad_6 = hand_cmd_norm_12[6:12] * REVO2_UPPER_LIMITS_RAD
            sonic_ms_list.append(float(wbc_out["timing_ms"]["total_ms"]))

            next_tick = self.sonic_tick + 1
            do_render = (k == open_loop_sonic_ticks - 1) or (render_every > 0 and (next_tick % render_every == 0))
            self._apply_targets_and_step_physics(
                wbc_out["body_q_target_hw_29"],
                lh_rad_6,
                rh_rad_6,
                render=do_render,
            )

            st_after = self._read_raw_state()
            tac_max_tick = float(np.max(st_after["tactile_10"]))
            active_f = int(np.sum(st_after["tactile_10"] > 0.05))
            lift_tick = float(st_after["bottle_pos"][2] - self._bottle_init_pos[2])
            p_bc = compute_bottle_point_world(st_after["bottle_pos"], st_after["bottle_quat_xyzw"], BOTTLE_CENTER_LOCAL_Z)
            d_plate_xy = float(np.linalg.norm(p_bc[:2] - st_after["plate_pos"][:2]))
            in_plate_now = bool(d_plate_xy <= PLATE_ACCEPT_RADIUS_M and st_after["bottle_pos"][2] >= 0.72)
            max_lift = max(max_lift, lift_tick)
            max_tac_n = max(max_tac_n, tac_max_tick)

            if st_after["up_z"] < 0.55 or st_after["root_pos"][2] < 0.45:
                fell = True
            crush_tick = bool(crush_force_limit_n > 0.0 and tac_max_tick > crush_force_limit_n)
            if crush_tick:
                crush_any = True

            if cur_step_rec is not None:
                cur_step_rec["lift_m"] = max(cur_step_rec["lift_m"], lift_tick)
                cur_step_rec["max_tac_n"] = max(cur_step_rec["max_tac_n"], tac_max_tick)
                cur_step_rec["active_fingers"] = max(cur_step_rec["active_fingers"], active_f)
                cur_step_rec["in_plate_now"] = in_plate_now
                cur_step_rec["fallen"] = cur_step_rec["fallen"] or fell
                cur_step_rec["crush_violated"] = cur_step_rec["crush_violated"] or crush_tick

            if on_tick is not None and do_render:
                step_info = {
                    "sonic_ms": float(wbc_out["timing_ms"]["total_ms"]),
                    "hand_target_norm_12": hand_cmd_norm_12,
                    "hand_delta_l2": float(np.linalg.norm(cur_a_exec_18[:12] - a_ref_hand_12)),
                    "wrist_delta_l2": float(np.linalg.norm(delta_wrist_6)),
                    "tactile_max_n": tac_max_tick,
                    "crush_violated": crush_tick,
                    "fallen": fell,
                }
                on_tick(self.sonic_tick, st_after, step_info)

            if fell or crush_tick:
                break

        obs = self.get_vla_observation(include_third_person=include_third_person)
        obs["chunk_stats"] = {
            "sonic_ticks_executed": len(sonic_ms_list),
            "sonic_ms_mean": float(np.mean(sonic_ms_list)) if sonic_ms_list else 0.0,
            "sonic_ms_max": float(np.max(sonic_ms_list)) if sonic_ms_list else 0.0,
            "fallen": fell,
            "crush_violated": crush_any,
        }
        chunk_info = {
            "step_records": step_records,
            "max_bottle_lift_m": max_lift,
            "max_tactile_n": max_tac_n,
            "fallen": fell,
            "crush_violated": crush_any,
        }
        return obs, chunk_info

    def check_hand_mimic_error(self) -> float:
        """Verify 10 distal mimic joints follow active proximal joints per HAND_MIMIC_RATIOS."""
        st = self._read_raw_state()
        q = st["q_all"]
        errs = []
        for distal, (prox, ratio) in HAND_MIMIC_RATIOS.items():
            qp = float(q[self.j_idx[prox]])
            qd = float(q[self.j_idx[distal]])
            if abs(qp) > 0.12:
                errs.append(abs((qd / qp) - ratio))
        return max(errs) if errs else 0.0
