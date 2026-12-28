"""Pure-Python 50 Hz SONIC Whole-Body Controller + Kinematic Locomotion Planner
for Unitree G1 EDU U8 (29-DoF) + BrainCo Revo2 (2 x 6 active hand DoFs) in Isaac Sim.

Runs entirely in-process inside Isaac Sim's Python environment via ONNX Runtime GPU
(CUDAExecutionProvider) — zero TensorRT compilation, zero C++ build, zero CycloneDDS.

Mathematically aligned 1:1 with GR00T-WholeBodyControl/gear_sonic_deploy:
  - policy_parameters.hpp (joint orderings, default_angles, action scales, PID gains)
  - math_utils.hpp (wxyz quaternions, heading extraction, 6D rotation flattening)
  - localmotion_kplanner.hpp / localmotion_kplanner_tensorrt.hpp (V2 11-input planner,
    30 Hz -> 50 Hz linear/SLERP resampling, 8-frame cross-fade blending)
  - g1_deploy_onnx_ref.cpp (YAML-driven observation registry, 10-frame oldest-first
    history ring buffer, upper-body 17-DoF override on top of locomotion lower body)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
import math
import os
import time
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation as ScipyRotation
import yaml

LOCAL_SONIC_RELEASE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "models", "sonic_release")
)

from isaac_sim4OpenHLM.config.g1_edu_u8_revo2_cfg import (
    ISAACLAB_TO_MUJOCO_29,
    LOWER_BODY_MUJOCO_IN_ISAACLAB_IDX_12,
    MUJOCO_TO_ISAACLAB_29,
    REVO2_UPPER_LIMITS_RAD,
    SONIC_ACTION_SCALE_29,
    SONIC_DEFAULT_ANGLES_29,
    SONIC_DEPLOY_ROOT,
    UPPER_BODY_ISAACLAB_IDX_17,
    UPPER_BODY_MUJOCO_IN_ISAACLAB_ORDER_17,
    WRIST_ISAACLAB_IDX_6,
    unpack_vla_action,
)


class LocomotionMode(IntEnum):
    IDLE = 0
    SLOW_WALK = 1       # 0.1 ~ 0.8 m/s
    WALK = 2            # 0.8 ~ 2.5 m/s
    RUN = 3             # 2.5 ~ 7.5 m/s
    IDEL_SQUAT = 4
    IDEL_KNEEL_TWO_LEGS = 5
    IDEL_KNEEL = 6
    IDEL_LYING_FACE_DOWN = 7
    CRAWLING = 8
    IDEL_BOXING = 9
    WALK_BOXING = 10
    LEFT_PUNCH = 11
    RIGHT_PUNCH = 12
    RANDOM_PUNCH = 13
    ELBOW_CRAWLING = 14
    LEFT_HOOK = 15
    RIGHT_HOOK = 16
    FORWARD_JUMP = 17
    STEALTH_WALK = 18
    INJURED_WALK = 19
    LEDGE_WALKING = 20
    OBJECT_CARRYING = 21
    STEALTH_WALK_2 = 22
    HAPPY_DANCE_WALK = 23
    ZOMBIE_WALK = 24
    GUN_WALK = 25
    SCARE_WALK = 26


STATIC_MODES = {
    LocomotionMode.IDLE,
    LocomotionMode.IDEL_SQUAT,
    LocomotionMode.IDEL_KNEEL_TWO_LEGS,
    LocomotionMode.IDEL_KNEEL,
    LocomotionMode.IDEL_LYING_FACE_DOWN,
    LocomotionMode.IDEL_BOXING,
}


# ---------------------------------------------------------------------------
# Exact wxyz quaternion math (ported 1:1 from math_utils.hpp)
# ---------------------------------------------------------------------------
def xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def quat_unit(q: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < eps:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q_w = q[0]
    q_vec = q[1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = np.cross(q_vec, v) * (2.0 * q_w)
    c = q_vec * (2.0 * float(np.dot(q_vec, v)))
    return a + b + c


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_unit(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat_to_6d(R: np.ndarray) -> np.ndarray:
    """First 2 columns flattened row-wise: [R00, R01, R10, R11, R20, R21]."""
    return np.array([R[0, 0], R[0, 1], R[1, 0], R[1, 1], R[2, 0], R[2, 1]], dtype=np.float64)


def calc_heading_quat(q: np.ndarray) -> np.ndarray:
    return quat_unit(np.array([q[0], 0.0, 0.0, q[3]], dtype=np.float64))


def calc_heading_quat_inv(q: np.ndarray) -> np.ndarray:
    h = calc_heading_quat(q)
    return np.array([h[0], 0.0, 0.0, -h[3]], dtype=np.float64)


def euler_z_to_quat(yaw_rad: float) -> np.ndarray:
    half = 0.5 * yaw_rad
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = quat_unit(q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_to_euler_rpy(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternion to intrinsic XYZ [roll, pitch, yaw] in radians."""
    w, x, y, z = quat_unit(q)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw], dtype=np.float64)


def euler_xyz_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert intrinsic XYZ Euler angles (rad) to wxyz quaternion (matches sonic_g1_env.py)."""
    x, y, z, w = ScipyRotation.from_euler("xyz", [roll, pitch, yaw], degrees=False).as_quat()
    return quat_unit(np.array([w, x, y, z], dtype=np.float64))


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    q1_adj = -q1 if dot < 0.0 else q1
    dot = abs(dot)
    if dot > 0.9995:
        return quat_unit(q0 + t * (q1_adj - q0))
    theta = math.acos(min(1.0, dot))
    sin_theta = math.sin(theta)
    f0 = math.sin((1.0 - t) * theta) / sin_theta
    f1 = math.sin(t * theta) / sin_theta
    return quat_unit(f0 * q0 + f1 * q1_adj)


# ---------------------------------------------------------------------------
# Configuration & Data Structures
# ---------------------------------------------------------------------------
@dataclass
class SonicWBCConfig:
    policy_variant: str = "sonic_v1_1"  # "sonic_v1_1" | "release" | "low_latency"
    deploy_root: str = "auto"  # "auto" checks OpenHLM/src/isaac_sim4OpenHLM/models/sonic_release first, then SONIC_DEPLOY_ROOT
    use_gpu: bool = True
    load_planner: bool = True
    planner_use_gpu: bool = True
    control_dt: float = 0.02  # 50 Hz
    replan_interval_s: float = 0.60  # replan every 0.6 s during locomotion (matches planner ~1.3s horizon cleanly)
    replan_dir_thresh_rad: float = 0.12  # ~7 deg direction hysteresis to avoid per-tick continuous replanning
    replan_speed_thresh: float = 0.05    # m/s speed change threshold for immediate replan
    replan_height_thresh: float = 0.03   # m height change threshold for immediate replan
    motion_look_ahead_steps: int = 2  # 2 * 0.02s = 0.04s (matches PlannerConfig)
    blend_num_frames: int = 8         # 8-frame cross-fade on replan (matches CurrentFrameAdvancement)
    default_height: float = 0.788740
    initial_random_seed: int = 1234
    encoder_mode_id: int = 0          # 0 = "g1" full-body joint + orientation tracking


@dataclass
class SonicMotionSequence:
    timesteps: int
    body_pos: np.ndarray      # (T, 3) float64
    body_quat: np.ndarray     # (T, 4) float64 wxyz
    joint_pos: np.ndarray     # (T, 29) float64 IsaacLab order
    joint_vel: np.ndarray     # (T, 29) float64 IsaacLab order


@dataclass
class _HistoryEntry:
    base_quat: np.ndarray     # (4,) wxyz
    base_ang_vel: np.ndarray  # (3,) body frame rad/s
    body_q_rel: np.ndarray    # (29,) IsaacLab order, relative to default_angles
    body_dq: np.ndarray       # (29,) IsaacLab order
    last_action: np.ndarray   # (29,) IsaacLab order raw decoder output


_ORT_DLLS_PRELOADED = False


def _make_ort_session(onnx_path: str, use_gpu: bool) -> ort.InferenceSession:
    global _ORT_DLLS_PRELOADED
    if use_gpu and not _ORT_DLLS_PRELOADED and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls(cuda=True, cudnn=True)
        except Exception:
            pass
        _ORT_DLLS_PRELOADED = True

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.log_severity_level = 3  # suppress benign ScatterND / Memcpy warnings
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
    avail = ort.get_available_providers()
    providers = [p for p in providers if p in avail]
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=providers)


# ---------------------------------------------------------------------------
# Kinematic Locomotion Planner (planner_sonic.onnx V2, 11 inputs)
# ---------------------------------------------------------------------------
class SonicKinematicPlanner:
    """Bit-exact Python port of LocalMotionPlannerBase + LocalMotionPlannerTensorRT (V2)."""

    def __init__(self, planner_onnx_path: str, cfg: SonicWBCConfig):
        self.cfg = cfg
        self.session = _make_ort_session(planner_onnx_path, use_gpu=cfg.planner_use_gpu)
        self.active_provider = self.session.get_providers()[0]
        # Exact V2 allowed_pred_num_tokens from localmotion_kplanner_tensorrt.hpp lines 97-102:
        # tokens 9, 10, 11 allowed -> ~36-44 frames @ 30 Hz = 60-73 frames @ 50 Hz
        self._allowed_tokens = np.array([[0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=np.int64)
        self._has_specific_target = np.zeros((1, 1), dtype=np.int64)
        self._specific_pos = np.zeros((1, 4, 3), dtype=np.float32)
        self._specific_hdg = np.zeros((1, 4), dtype=np.float32)
        self._seed = int(cfg.initial_random_seed)

    def _run_onnx(
        self,
        context_qpos: np.ndarray,
        mode: int,
        target_vel: float,
        target_height: float,
        movement_dir: np.ndarray,
        facing_dir: np.ndarray,
    ) -> tuple[SonicMotionSequence, float]:
        t0 = time.perf_counter()
        inputs = {
            "context_mujoco_qpos": context_qpos.astype(np.float32).reshape(1, 4, 36),
            "target_vel": np.array([target_vel], dtype=np.float32),
            "mode": np.array([int(mode)], dtype=np.int64),
            "movement_direction": np.asarray(movement_dir, dtype=np.float32).reshape(1, 3),
            "facing_direction": np.asarray(facing_dir, dtype=np.float32).reshape(1, 3),
            "random_seed": np.array([self._seed], dtype=np.int64),
            "has_specific_target": self._has_specific_target,
            "specific_target_positions": self._specific_pos,
            "specific_target_headings": self._specific_hdg,
            "allowed_pred_num_tokens": self._allowed_tokens,
            "height": np.array([target_height], dtype=np.float32),
        }
        qpos_out, num_frames_out = self.session.run(None, inputs)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        n30 = int(num_frames_out[0])
        if n30 <= 1 or n30 > 64:
            raise RuntimeError(f"Planner returned invalid num_pred_frames={n30}")
        raw = qpos_out[0, :n30, :].astype(np.float64)
        if not np.isfinite(raw).all():
            raise RuntimeError("Planner output contains NaN/Inf")
        seq = self._resample_30hz_to_50hz(raw)
        return seq, infer_ms

    @staticmethod
    def _resample_30hz_to_50hz(raw_30hz: np.ndarray) -> SonicMotionSequence:
        """Exact port of LocalMotionPlannerBase::ResampleGeneratedSequence50Hz."""
        n30 = raw_30hz.shape[0]
        n50 = int(math.floor((n30 / 30.0) * 50.0))
        body_pos = np.empty((n50, 3), dtype=np.float64)
        body_quat = np.empty((n50, 4), dtype=np.float64)
        joint_pos = np.empty((n50, 29), dtype=np.float64)

        for f50 in range(n50):
            f30 = (f50 / 50.0) * 30.0
            f0 = int(math.floor(f30))
            f1 = min(f0 + 1, n30 - 1)
            alpha = f30 - f0
            w0 = 1.0 - alpha
            w1 = alpha

            body_pos[f50] = w0 * raw_30hz[f0, 0:3] + w1 * raw_30hz[f1, 0:3]
            body_quat[f50] = quat_slerp(raw_30hz[f0, 3:7], raw_30hz[f1, 3:7], alpha)
            # raw_30hz[:, 7:36] is in MuJoCo order; convert to IsaacLab order via MUJOCO_TO_ISAACLAB_29
            q_mj = w0 * raw_30hz[f0, 7:36] + w1 * raw_30hz[f1, 7:36]
            joint_pos[f50] = q_mj[MUJOCO_TO_ISAACLAB_29]

        joint_vel = np.empty_like(joint_pos)
        joint_vel[:-1] = (joint_pos[1:] - joint_pos[:-1]) * 50.0
        joint_vel[-1] = joint_vel[-2]
        return SonicMotionSequence(
            timesteps=n50,
            body_pos=body_pos,
            body_quat=body_quat,
            joint_pos=joint_pos,
            joint_vel=joint_vel,
        )

    def plan_initial(self, body_q_hw_29: np.ndarray) -> tuple[SonicMotionSequence, float]:
        """Exact port of LocalMotionPlannerBase::Initialize."""
        ctx = np.zeros((4, 36), dtype=np.float32)
        ctx[:, 2] = float(self.cfg.default_height)
        ctx[:, 3] = 1.0  # wxyz identity [1, 0, 0, 0]
        ctx[:, 7:36] = np.asarray(body_q_hw_29, dtype=np.float32).reshape(29)
        return self._run_onnx(
            context_qpos=ctx,
            mode=int(LocomotionMode.IDLE),
            target_vel=-1.0,
            target_height=-1.0,
            movement_dir=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            facing_dir=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        )

    def replan(
        self,
        existing_motion: SonicMotionSequence,
        current_frame: int,
        mode: int,
        target_vel: float,
        target_height: float,
        movement_dir: np.ndarray,
        facing_dir: np.ndarray,
    ) -> tuple[SonicMotionSequence, int, float]:
        """Exact port of UpdatePlanning + UpdateContextFromMotion."""
        gen_frame = current_frame + self.cfg.motion_look_ahead_steps
        gen_time = gen_frame / 50.0
        T = existing_motion.timesteps
        ctx = np.zeros((4, 36), dtype=np.float32)
        for n in range(4):
            t = gen_time + n / 30.0
            f50 = t * 50.0
            f0 = min(int(math.floor(f50)), T - 1)
            f1 = min(f0 + 1, T - 1)
            alpha = f50 - math.floor(f50)
            w0 = 1.0 - alpha
            w1 = alpha
            ctx[n, 0:3] = (w0 * existing_motion.body_pos[f0] + w1 * existing_motion.body_pos[f1]).astype(np.float32)
            ctx[n, 3:7] = quat_slerp(existing_motion.body_quat[f0], existing_motion.body_quat[f1], alpha).astype(np.float32)
            # Existing joint_pos is in IsaacLab order -> write into MuJoCo order slots
            q_il = w0 * existing_motion.joint_pos[f0] + w1 * existing_motion.joint_pos[f1]
            ctx[n, 7:36] = q_il[ISAACLAB_TO_MUJOCO_29].astype(np.float32)

        seq, infer_ms = self._run_onnx(
            context_qpos=ctx,
            mode=mode,
            target_vel=target_vel,
            target_height=target_height,
            movement_dir=movement_dir,
            facing_dir=facing_dir,
        )
        return seq, gen_frame, infer_ms

    @staticmethod
    def blend_motions(
        old_motion: SonicMotionSequence,
        new_motion: SonicMotionSequence,
        current_frame: int,
        gen_frame: int,
        blend_num_frames: int = 8,
    ) -> SonicMotionSequence:
        """Exact port of CurrentFrameAdvancement 8-frame cross-fade rebase."""
        new_len = (gen_frame - current_frame) + new_motion.timesteps
        if new_len <= 0:
            return old_motion

        blend_start = max(0, gen_frame - current_frame)
        body_pos = np.empty((new_len, 3), dtype=np.float64)
        body_quat = np.empty((new_len, 4), dtype=np.float64)
        joint_pos = np.empty((new_len, 29), dtype=np.float64)
        joint_vel = np.empty((new_len, 29), dtype=np.float64)

        T_old = old_motion.timesteps
        T_new = new_motion.timesteps
        for f in range(new_len):
            f_old = min(max(f + current_frame, 0), T_old - 1)
            f_new = min(max((f + current_frame) - gen_frame, 0), T_new - 1)
            w_new = min(max((f - blend_start) / float(blend_num_frames), 0.0), 1.0)
            w_old = 1.0 - w_new

            joint_pos[f] = w_old * old_motion.joint_pos[f_old] + w_new * new_motion.joint_pos[f_new]
            joint_vel[f] = w_old * old_motion.joint_vel[f_old] + w_new * new_motion.joint_vel[f_new]
            body_pos[f] = w_old * old_motion.body_pos[f_old] + w_new * new_motion.body_pos[f_new]
            body_quat[f] = quat_slerp(old_motion.body_quat[f_old], new_motion.body_quat[f_new], w_new)

        return SonicMotionSequence(
            timesteps=new_len,
            body_pos=body_pos,
            body_quat=body_quat,
            joint_pos=joint_pos,
            joint_vel=joint_vel,
        )


# ---------------------------------------------------------------------------
# SONIC 50 Hz Whole-Body Controller (Encoder + Decoder + Planner + Revo2 Hands)
# ---------------------------------------------------------------------------
class SonicWholeBodyController:
    """In-process 50 Hz SONIC WBC controller supporting sonic_v1_1 / release / low_latency."""

    # Exact observation registry dimensions from g1_deploy_onnx_ref.cpp GetObservationRegistry()
    OBS_DIMS = {
        "token_state": 64,
        "encoder_mode": 3,
        "encoder_mode_4": 4,
        "motion_joint_positions": 29,
        "motion_joint_velocities": 29,
        "motion_joint_positions_10frame_step5": 290,
        "motion_joint_velocities_10frame_step5": 290,
        "motion_joint_positions_10frame_step1": 290,
        "motion_joint_velocities_10frame_step1": 290,
        "motion_root_z_position": 1,
        "motion_root_z_position_10frame_step5": 10,
        "motion_root_z_position_10frame_step1": 10,
        "motion_anchor_orientation": 6,
        "motion_anchor_orientation_10frame_step5": 60,
        "motion_anchor_orientation_10frame_step1": 60,
        "motion_anchor_orientation_heading": 6,
        "motion_anchor_orientation_heading_10frame_step5": 60,
        "motion_anchor_orientation_heading_10frame_step1": 60,
        "motion_joint_positions_lowerbody_10frame_step5": 120,
        "motion_joint_velocities_lowerbody_10frame_step5": 120,
        "motion_joint_positions_lowerbody_10frame_step1": 120,
        "motion_joint_velocities_lowerbody_10frame_step1": 120,
        "vr_3point_local_target": 9,
        "vr_3point_local_orn_target": 12,
        "smpl_joints_10frame_step1": 720,
        "smpl_joints_4frame_step1": 288,
        "smpl_anchor_orientation_10frame_step1": 60,
        "smpl_anchor_orientation_4frame_step1": 24,
        "smpl_anchor_orientation_heading_10frame_step1": 60,
        "motion_joint_positions_wrists_10frame_step1": 60,
        "motion_joint_positions_wrists_4frame_step1": 24,
        "his_base_angular_velocity_10frame_step1": 30,
        "his_body_joint_positions_10frame_step1": 290,
        "his_body_joint_velocities_10frame_step1": 290,
        "his_last_actions_10frame_step1": 290,
        "his_gravity_dir_10frame_step1": 30,
        "his_base_angular_velocity_4frame_step1": 12,
        "his_body_joint_positions_4frame_step1": 116,
        "his_body_joint_velocities_4frame_step1": 116,
        "his_last_actions_4frame_step1": 116,
        "his_gravity_dir_4frame_step1": 12,
    }

    def __init__(self, cfg: SonicWBCConfig | None = None):
        self.cfg = cfg or SonicWBCConfig()
        if self.cfg.deploy_root == "auto":
            cand_local = os.path.join(LOCAL_SONIC_RELEASE_ROOT, "policy", self.cfg.policy_variant, "model_encoder.onnx")
            resolved_root = LOCAL_SONIC_RELEASE_ROOT if os.path.exists(cand_local) else SONIC_DEPLOY_ROOT
        else:
            resolved_root = self.cfg.deploy_root
        self.resolved_deploy_root = resolved_root

        policy_dir = os.path.join(resolved_root, "policy", self.cfg.policy_variant)
        obs_yaml_path = os.path.join(policy_dir, "observation_config.yaml")
        encoder_onnx_path = os.path.join(policy_dir, "model_encoder.onnx")
        decoder_onnx_path = os.path.join(policy_dir, "model_decoder.onnx")
        planner_onnx_path = os.path.join(resolved_root, "planner", "target_vel", "V2", "planner_sonic.onnx")
        if not os.path.exists(planner_onnx_path):
            planner_onnx_path = os.path.join(SONIC_DEPLOY_ROOT, "planner", "target_vel", "V2", "planner_sonic.onnx")

        required_paths = [obs_yaml_path, encoder_onnx_path, decoder_onnx_path]
        if self.cfg.load_planner:
            required_paths.append(planner_onnx_path)
        for p in required_paths:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Required SONIC asset not found: {p}")

        with open(obs_yaml_path, "r", encoding="utf-8") as f:
            self.obs_cfg = yaml.safe_load(f)

        self.encoder_sess = _make_ort_session(encoder_onnx_path, use_gpu=self.cfg.use_gpu)
        self.decoder_sess = _make_ort_session(decoder_onnx_path, use_gpu=self.cfg.use_gpu)
        self.planner = SonicKinematicPlanner(planner_onnx_path, self.cfg) if self.cfg.load_planner else None

        self.encoder_input_name = self.encoder_sess.get_inputs()[0].name
        self.decoder_input_name = self.decoder_sess.get_inputs()[0].name
        self.encoder_in_dim = int(self.encoder_sess.get_inputs()[0].shape[1])
        self.decoder_in_dim = int(self.decoder_sess.get_inputs()[0].shape[1])
        self.token_dim = int(self.obs_cfg["encoder"]["dimension"])

        # Precompute observation slice offsets for encoder & decoder
        self.decoder_obs_specs: list[tuple[str, int, int]] = []
        off = 0
        for item in self.obs_cfg["observations"]:
            if not item.get("enabled", True):
                continue
            name = item["name"]
            dim = self.token_dim if name == "token_state" else self.OBS_DIMS[name]
            self.decoder_obs_specs.append((name, off, dim))
            off += dim
        if off != self.decoder_in_dim:
            raise ValueError(f"Decoder obs dim mismatch: YAML={off} vs ONNX={self.decoder_in_dim}")

        self.encoder_obs_specs: list[tuple[str, int, int]] = []
        off = 0
        for item in self.obs_cfg["encoder"]["encoder_observations"]:
            if not item.get("enabled", True):
                continue
            name = item["name"]
            dim = self.OBS_DIMS[name]
            self.encoder_obs_specs.append((name, off, dim))
            off += dim
        if off != self.encoder_in_dim:
            raise ValueError(f"Encoder obs dim mismatch: YAML={off} vs ONNX={self.encoder_in_dim}")

        # Required encoder observations for active mode_id (default mode_id=0 -> "g1")
        self.mode_required_obs: dict[int, set[str]] = {}
        for m in self.obs_cfg["encoder"].get("encoder_modes", []):
            self.mode_required_obs[int(m["mode_id"])] = set(m["required_observations"])

        # Runtime state
        self.history: deque[_HistoryEntry] = deque(maxlen=16)
        self.last_action_isaac = np.zeros(29, dtype=np.float64)
        self.current_motion: SonicMotionSequence | None = None
        self.current_frame: int = 0
        self.init_base_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.init_ref_root_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.delta_heading: float = 0.0

        # Active locomotion command (planner global frame, initial yaw = 0)
        self.cmd_mode: int = int(LocomotionMode.IDLE)
        self.cmd_movement_dir = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.cmd_facing_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.cmd_speed: float = -1.0
        self.cmd_height: float = -1.0
        self._last_planned_cmd: dict[str, Any] | None = None
        self._time_since_replan: float = 0.0
        self._vla_facing_yaw: float = 0.0
        self.stream_mode: bool = False

        # Optional 17-DoF upper-body override (IsaacLab order, matching upper_body_joint_isaaclab_order_in_isaaclab_index)
        self.has_upper_body_override: bool = False
        self.direct_arm_override: bool = False
        self.upper_body_q_il_17 = np.zeros(17, dtype=np.float64)
        self.upper_body_dq_il_17 = np.zeros(17, dtype=np.float64)
        self.upper_body_q_hw_17 = np.zeros(17, dtype=np.float64)

        # Active 12-DoF BrainCo Revo2 hand targets (Stark order, clipped to physical limits)
        self.left_hand_target_6 = np.zeros(6, dtype=np.float64)
        self.right_hand_target_6 = np.zeros(6, dtype=np.float64)

    def reset(
        self,
        base_quat_wxyz: np.ndarray,
        base_ang_vel_b: np.ndarray,
        body_q_hw_29: np.ndarray,
        body_dq_hw_29: np.ndarray,
    ) -> float:
        """Initialize history buffer, heading alignment, and initial IDLE planner motion."""
        q_wxyz = quat_unit(base_quat_wxyz)
        ang_vel = np.asarray(base_ang_vel_b, dtype=np.float64).reshape(3)
        q_hw = np.asarray(body_q_hw_29, dtype=np.float64).reshape(29)
        dq_hw = np.asarray(body_dq_hw_29, dtype=np.float64).reshape(29)

        self.last_action_isaac = np.zeros(29, dtype=np.float64)
        q_rel_il = q_hw[MUJOCO_TO_ISAACLAB_29] - SONIC_DEFAULT_ANGLES_29[MUJOCO_TO_ISAACLAB_29]
        dq_il = dq_hw[MUJOCO_TO_ISAACLAB_29]

        self.history.clear()
        init_entry = _HistoryEntry(
            base_quat=q_wxyz.copy(),
            base_ang_vel=ang_vel.copy(),
            body_q_rel=q_rel_il.copy(),
            body_dq=dq_il.copy(),
            last_action=np.zeros(29, dtype=np.float64),
        )
        for _ in range(16):
            self.history.append(init_entry)

        # Initial motion sequence: use planner IDLE rollout if loaded, otherwise static hold sequence
        if self.planner is not None:
            self.current_motion, init_planner_ms = self.planner.plan_initial(q_hw)
            self.stream_mode = False
        else:
            t_hold = 60
            q_il_hold = np.tile(q_hw[MUJOCO_TO_ISAACLAB_29].reshape(1, 29), (t_hold, 1))
            b_pos = np.zeros((t_hold, 3), dtype=np.float64)
            b_pos[:, 2] = float(self.cfg.default_height)
            b_quat = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64), (t_hold, 1))
            self.current_motion = SonicMotionSequence(
                timesteps=t_hold,
                body_pos=b_pos,
                body_quat=b_quat,
                joint_pos=q_il_hold,
                joint_vel=np.zeros_like(q_il_hold),
            )
            init_planner_ms = 0.0
            self.stream_mode = True
        self.current_frame = 0
        self.init_base_quat = q_wxyz.copy()
        self.init_ref_root_quat = self.current_motion.body_quat[0].copy()
        self.delta_heading = 0.0

        self.cmd_mode = int(LocomotionMode.IDLE)
        self.cmd_movement_dir = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.cmd_facing_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.cmd_speed = -1.0
        self.cmd_height = -1.0
        self._last_planned_cmd = self._cmd_signature()
        self._time_since_replan = 0.0
        self._vla_facing_yaw = 0.0

        self.has_upper_body_override = False
        self.direct_arm_override = False
        self.left_hand_target_6[:] = 0.0
        self.right_hand_target_6[:] = 0.0
        return init_planner_ms

    def _cmd_signature(self) -> dict[str, Any]:
        return {
            "mode": self.cmd_mode,
            "mdir": self.cmd_movement_dir.copy(),
            "fdir": self.cmd_facing_dir.copy(),
            "speed": float(self.cmd_speed),
            "height": float(self.cmd_height),
        }

    def _cmd_materially_changed(self, cur: dict[str, Any], prev: dict[str, Any] | None) -> bool:
        if prev is None:
            return True
        if cur["mode"] != prev["mode"]:
            return True
        if abs(cur["height"] - prev["height"]) >= self.cfg.replan_height_thresh:
            return True
        # Check facing direction angular change
        f_dot = float(np.clip(np.dot(cur["fdir"][:2], prev["fdir"][:2]), -1.0, 1.0))
        if math.acos(f_dot) >= self.cfg.replan_dir_thresh_rad:
            return True
        if cur["mode"] not in STATIC_MODES:
            if abs(cur["speed"] - prev["speed"]) >= self.cfg.replan_speed_thresh:
                return True
            mn_c = float(np.linalg.norm(cur["mdir"][:2]))
            mn_p = float(np.linalg.norm(prev["mdir"][:2]))
            if (mn_c > 1e-3) != (mn_p > 1e-3):
                return True
            if mn_c > 1e-3 and mn_p > 1e-3:
                m_dot = float(np.clip(np.dot(cur["mdir"][:2], prev["mdir"][:2]) / (mn_c * mn_p), -1.0, 1.0))
                if math.acos(m_dot) >= self.cfg.replan_dir_thresh_rad:
                    return True
        return False

    def set_locomotion_command(
        self,
        mode: LocomotionMode | int,
        movement_direction: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
        facing_direction: tuple[float, float, float] | np.ndarray = (1.0, 0.0, 0.0),
        speed: float = -1.0,
        height: float = -1.0,
    ) -> None:
        """Set high-level locomotion command in planner frame (initial robot heading = +X)."""
        self.cmd_mode = int(mode)
        mdir = np.asarray(movement_direction, dtype=np.float64).reshape(3)
        fdir = np.asarray(facing_direction, dtype=np.float64).reshape(3)
        fn = float(np.linalg.norm(fdir[:2]))
        if fn > 1e-6:
            fdir = np.array([fdir[0] / fn, fdir[1] / fn, 0.0], dtype=np.float64)
        else:
            fdir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        mn = float(np.linalg.norm(mdir[:2]))
        if mn > 1e-6 and self.cmd_mode not in STATIC_MODES:
            mdir = np.array([mdir[0] / mn, mdir[1] / mn, 0.0], dtype=np.float64)
        else:
            mdir = np.array([0.0, 0.0, 0.0], dtype=np.float64)

        self.cmd_movement_dir = mdir
        self.cmd_facing_dir = fdir
        self.cmd_speed = -1.0 if self.cmd_mode in STATIC_MODES else float(speed)
        self.cmd_height = float(height)

    def set_upper_body_target(
        self,
        upper_q_hw_17: np.ndarray | None = None,
        upper_dq_hw_17: np.ndarray | None = None,
        direct_arm_override: bool = False,
    ) -> None:
        """Override 17 upper-body joints (waist[3] + left_arm[7] + right_arm[7], MuJoCo order).
        Pass None to disable override and let the planner drive the full 29-DoF body.
        When direct_arm_override=True, SONIC still balances legs+waist with the 17-DoF reference
        while the 14 arm joints directly track upper_q_hw_17[3:17] via joint PD (ideal for
        precision contact-rich manipulation like bimanual open-palm clamping).
        """
        if upper_q_hw_17 is None:
            self.has_upper_body_override = False
            self.direct_arm_override = False
            return
        q17 = np.asarray(upper_q_hw_17, dtype=np.float64).reshape(17)
        dq17 = (
            np.zeros(17, dtype=np.float64)
            if upper_dq_hw_17 is None
            else np.asarray(upper_dq_hw_17, dtype=np.float64).reshape(17)
        )
        # Map MuJoCo upper-body [12..28] -> IsaacLab upper-body order [12,13,14,15,22,16,23,...]
        remap = UPPER_BODY_MUJOCO_IN_ISAACLAB_ORDER_17 - 12
        self.upper_body_q_hw_17 = q17.copy()
        self.upper_body_q_il_17 = q17[remap].copy()
        self.upper_body_dq_il_17 = dq17[remap].copy()
        self.has_upper_body_override = True
        self.direct_arm_override = bool(direct_arm_override)

    def set_hand_targets(
        self,
        left_hand_6: np.ndarray | None = None,
        right_hand_6: np.ndarray | None = None,
    ) -> None:
        """Set 6-channel Stark-order active joint targets (rad) for BrainCo Revo2 hands."""
        if left_hand_6 is not None:
            self.left_hand_target_6 = np.clip(
                np.asarray(left_hand_6, dtype=np.float64).reshape(6), 0.0, REVO2_UPPER_LIMITS_RAD
            )
        if right_hand_6 is not None:
            self.right_hand_target_6 = np.clip(
                np.asarray(right_hand_6, dtype=np.float64).reshape(6), 0.0, REVO2_UPPER_LIMITS_RAD
            )

    def _compute_apply_delta_heading(self) -> np.ndarray:
        init_heading = calc_heading_quat(self.init_base_quat)
        data_heading_inv = calc_heading_quat_inv(self.init_ref_root_quat)
        apply_dh = quat_mul(init_heading, data_heading_inv)
        if abs(self.delta_heading) > 1e-9:
            apply_dh = quat_mul(euler_z_to_quat(self.delta_heading), apply_dh)
        return apply_dh

    def _maybe_replan(self) -> float:
        if self.stream_mode or self.planner is None:
            return 0.0
        assert self.current_motion is not None
        sig = self._cmd_signature()
        cmd_changed = self._cmd_materially_changed(sig, self._last_planned_cmd)
        self._time_since_replan += self.cfg.control_dt
        is_static = self.cmd_mode in STATIC_MODES
        # Also trigger replan if lookahead window (45 frames) approaches end of trajectory during locomotion
        remaining_frames = self.current_motion.timesteps - self.current_frame
        need_replan = False
        if cmd_changed:
            need_replan = True
        elif not is_static and (
            self._time_since_replan >= self.cfg.replan_interval_s or remaining_frames <= 48
        ):
            need_replan = True

        if not need_replan:
            return 0.0

        new_seq, gen_frame, planner_ms = self.planner.replan(
            existing_motion=self.current_motion,
            current_frame=self.current_frame,
            mode=self.cmd_mode,
            target_vel=self.cmd_speed,
            target_height=self.cmd_height,
            movement_dir=self.cmd_movement_dir,
            facing_dir=self.cmd_facing_dir,
        )
        self.current_motion = self.planner.blend_motions(
            old_motion=self.current_motion,
            new_motion=new_seq,
            current_frame=self.current_frame,
            gen_frame=gen_frame,
            blend_num_frames=self.cfg.blend_num_frames,
        )
        # Rebase frame cursor to 0 (do NOT overwrite init_ref_root_quat so global turns are preserved!)
        self.current_frame = 0
        self._last_planned_cmd = sig
        self._time_since_replan = 0.0
        return planner_ms

    def _gather_motion_joint_positions(self, num_frames: int, step_size: int, joint_idx: np.ndarray | None = None) -> np.ndarray:
        assert self.current_motion is not None
        T = self.current_motion.timesteps
        out_cols = 29 if joint_idx is None else len(joint_idx)
        out = np.empty((num_frames, out_cols), dtype=np.float64)
        for fi in range(num_frames):
            tf = min(self.current_frame + fi * step_size, T - 1)
            q_il = self.current_motion.joint_pos[tf].copy()
            if self.has_upper_body_override and joint_idx is None:
                q_il[UPPER_BODY_ISAACLAB_IDX_17] = self.upper_body_q_il_17
            out[fi] = q_il if joint_idx is None else q_il[joint_idx]
        return out.reshape(-1)

    def _gather_motion_joint_velocities(self, num_frames: int, step_size: int, joint_idx: np.ndarray | None = None) -> np.ndarray:
        assert self.current_motion is not None
        T = self.current_motion.timesteps
        out_cols = 29 if joint_idx is None else len(joint_idx)
        out = np.empty((num_frames, out_cols), dtype=np.float64)
        for fi in range(num_frames):
            tf = min(self.current_frame + fi * step_size, T - 1)
            dq_il = self.current_motion.joint_vel[tf].copy()
            if self.has_upper_body_override and joint_idx is None:
                dq_il[UPPER_BODY_ISAACLAB_IDX_17] = self.upper_body_dq_il_17
            out[fi] = dq_il if joint_idx is None else dq_il[joint_idx]
        return out.reshape(-1)

    def _gather_motion_root_z(self, num_frames: int, step_size: int) -> np.ndarray:
        assert self.current_motion is not None
        T = self.current_motion.timesteps
        return np.array(
            [self.current_motion.body_pos[min(self.current_frame + fi * step_size, T - 1), 2] for fi in range(num_frames)],
            dtype=np.float64,
        )

    def _gather_anchor_orientation(self, num_frames: int, step_size: int, orientation_mode: int) -> np.ndarray:
        assert self.current_motion is not None
        T = self.current_motion.timesteps
        base_quat = self.history[-1].base_quat
        apply_dh = self._compute_apply_delta_heading()
        if orientation_mode == 1:
            left_quat = calc_heading_quat(base_quat)
        elif orientation_mode == 2:
            q0_ref = quat_mul(apply_dh, self.current_motion.body_quat[min(self.current_frame, T - 1)])
            left_quat = calc_heading_quat(q0_ref)
        else:
            left_quat = base_quat
        left_conj = quat_conjugate(left_quat)

        out = np.empty((num_frames, 6), dtype=np.float64)
        for fi in range(num_frames):
            tf = min(self.current_frame + fi * step_size, T - 1)
            new_ref_rot = quat_mul(apply_dh, self.current_motion.body_quat[tf])
            rel_q = quat_mul(left_conj, new_ref_rot)
            out[fi] = rotmat_to_6d(quat_to_rotmat(rel_q))
        return out.reshape(-1)

    def _run_encoder(self) -> tuple[np.ndarray, float]:
        buf = np.zeros(self.encoder_in_dim, dtype=np.float64)
        mode_id = self.cfg.encoder_mode_id
        required = self.mode_required_obs.get(mode_id, None)

        for name, off, dim in self.encoder_obs_specs:
            if required is not None and name not in required:
                continue  # stays zero for unused encoder branches (exact match to GatherEncoderObservations)
            if name in ("encoder_mode_4", "encoder_mode"):
                buf[off] = float(mode_id)
            elif name == "motion_joint_positions_10frame_step5":
                buf[off : off + dim] = self._gather_motion_joint_positions(10, 5)
            elif name == "motion_joint_velocities_10frame_step5":
                buf[off : off + dim] = self._gather_motion_joint_velocities(10, 5)
            elif name == "motion_joint_positions_10frame_step1":
                buf[off : off + dim] = self._gather_motion_joint_positions(10, 1)
            elif name == "motion_joint_velocities_10frame_step1":
                buf[off : off + dim] = self._gather_motion_joint_velocities(10, 1)
            elif name == "motion_root_z_position_10frame_step5":
                buf[off : off + dim] = self._gather_motion_root_z(10, 5)
            elif name == "motion_root_z_position":
                buf[off : off + dim] = self._gather_motion_root_z(1, 1)
            elif name == "motion_anchor_orientation_10frame_step5":
                buf[off : off + dim] = self._gather_anchor_orientation(10, 5, orientation_mode=0)
            elif name == "motion_anchor_orientation_10frame_step1":
                buf[off : off + dim] = self._gather_anchor_orientation(10, 1, orientation_mode=0)
            elif name == "motion_anchor_orientation":
                buf[off : off + dim] = self._gather_anchor_orientation(1, 1, orientation_mode=0)
            elif name == "motion_anchor_orientation_heading_10frame_step5":
                buf[off : off + dim] = self._gather_anchor_orientation(10, 5, orientation_mode=1)
            elif name == "motion_anchor_orientation_heading_10frame_step1":
                buf[off : off + dim] = self._gather_anchor_orientation(10, 1, orientation_mode=1)
            elif name == "motion_anchor_orientation_heading":
                buf[off : off + dim] = self._gather_anchor_orientation(1, 1, orientation_mode=1)
            elif name == "motion_joint_positions_lowerbody_10frame_step5":
                buf[off : off + dim] = self._gather_motion_joint_positions(10, 5, LOWER_BODY_MUJOCO_IN_ISAACLAB_IDX_12)
            elif name == "motion_joint_velocities_lowerbody_10frame_step5":
                buf[off : off + dim] = self._gather_motion_joint_velocities(10, 5, LOWER_BODY_MUJOCO_IN_ISAACLAB_IDX_12)
            elif name == "motion_joint_positions_wrists_10frame_step1":
                buf[off : off + dim] = self._gather_motion_joint_positions(10, 1, WRIST_ISAACLAB_IDX_6)
            else:
                raise NotImplementedError(f"Encoder observation '{name}' required by mode {mode_id} not implemented")

        t0 = time.perf_counter()
        tokens = self.encoder_sess.run(None, {self.encoder_input_name: buf.astype(np.float32).reshape(1, -1)})[0]
        enc_ms = (time.perf_counter() - t0) * 1000.0
        return tokens[0].astype(np.float64), enc_ms

    def _get_history_oldest_first(self, num_frames: int) -> list[_HistoryEntry]:
        hist_list = list(self.history)
        return hist_list[-num_frames:]

    def _run_decoder(self, tokens: np.ndarray) -> tuple[np.ndarray, float]:
        buf = np.zeros(self.decoder_in_dim, dtype=np.float64)
        for name, off, dim in self.decoder_obs_specs:
            if name == "token_state":
                buf[off : off + dim] = tokens
            elif name.startswith("his_base_angular_velocity_"):
                nf = 10 if "10frame" in name else 4
                entries = self._get_history_oldest_first(nf)
                buf[off : off + dim] = np.concatenate([e.base_ang_vel for e in entries])
            elif name.startswith("his_body_joint_positions_"):
                nf = 10 if "10frame" in name else 4
                entries = self._get_history_oldest_first(nf)
                buf[off : off + dim] = np.concatenate([e.body_q_rel for e in entries])
            elif name.startswith("his_body_joint_velocities_"):
                nf = 10 if "10frame" in name else 4
                entries = self._get_history_oldest_first(nf)
                buf[off : off + dim] = np.concatenate([e.body_dq for e in entries])
            elif name.startswith("his_last_actions_"):
                nf = 10 if "10frame" in name else 4
                entries = self._get_history_oldest_first(nf)
                buf[off : off + dim] = np.concatenate([e.last_action for e in entries])
            elif name.startswith("his_gravity_dir_"):
                nf = 10 if "10frame" in name else 4
                entries = self._get_history_oldest_first(nf)
                g_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                buf[off : off + dim] = np.concatenate(
                    [quat_rotate(quat_conjugate(e.base_quat), g_down) for e in entries]
                )
            else:
                raise NotImplementedError(f"Decoder observation '{name}' not implemented")

        t0 = time.perf_counter()
        action = self.decoder_sess.run(None, {self.decoder_input_name: buf.astype(np.float32).reshape(1, -1)})[0]
        dec_ms = (time.perf_counter() - t0) * 1000.0
        return action[0].astype(np.float64), dec_ms

    def _snapshot_encoder_reference_32(self) -> tuple[np.ndarray, np.ndarray]:
        """Snapshot exact 29-D body joint ref (MuJoCo order) + 3-D root [roll, pitch, yaw_vel]
        in planner reference frame at the exact cursor consumed by `_run_encoder()`.

        Directly matches `set_body_chunk_32()` frame convention (without double-applying `apply_dh`),
        guaranteeing zero-lag round-trip replay through `sonic_release` stream mode.
        """
        assert self.current_motion is not None
        T = self.current_motion.timesteps
        f0 = min(self.current_frame, T - 1)
        f1 = min(self.current_frame + 1, T - 1)

        q_il = self.current_motion.joint_pos[f0].copy()
        if self.has_upper_body_override:
            q_il[UPPER_BODY_ISAACLAB_IDX_17] = self.upper_body_q_il_17
        ref_body_hw_29 = q_il[ISAACLAB_TO_MUJOCO_29].astype(np.float32)

        rpy0 = quat_to_euler_rpy(self.current_motion.body_quat[f0])
        rpy1 = quat_to_euler_rpy(self.current_motion.body_quat[f1])
        dyaw = math.atan2(math.sin(rpy1[2] - rpy0[2]), math.cos(rpy1[2] - rpy0[2]))
        ref_yaw_vel = float(dyaw / self.cfg.control_dt)
        ref_root_3 = np.array([rpy0[0], rpy0[1], ref_yaw_vel], dtype=np.float32)
        return ref_body_hw_29, ref_root_3

    def step(
        self,
        base_quat_wxyz: np.ndarray,
        base_ang_vel_b: np.ndarray,
        body_q_hw_29: np.ndarray,
        body_dq_hw_29: np.ndarray,
    ) -> dict[str, Any]:
        """Run one 50 Hz closed-loop SONIC tick.

        Returns dict with:
          - body_q_target_hw_29: (29,) float64 joint position targets in MuJoCo/hardware order
          - left_hand_target_6:  (6,)  float64 Revo2 left active targets
          - right_hand_target_6: (6,)  float64 Revo2 right active targets
          - raw_action_isaac_29: (29,) float64 raw decoder output
          - timing_ms: dict(planner_ms, encoder_ms, decoder_ms, total_ms)
        """
        t_start = time.perf_counter()
        q_wxyz = quat_unit(base_quat_wxyz)
        ang_vel = np.asarray(base_ang_vel_b, dtype=np.float64).reshape(3)
        q_hw = np.asarray(body_q_hw_29, dtype=np.float64).reshape(29)
        dq_hw = np.asarray(body_dq_hw_29, dtype=np.float64).reshape(29)

        # 1. Log current state into history (with previous tick's last_action_isaac, exact match to Control())
        q_rel_il = q_hw[MUJOCO_TO_ISAACLAB_29] - SONIC_DEFAULT_ANGLES_29[MUJOCO_TO_ISAACLAB_29]
        dq_il = dq_hw[MUJOCO_TO_ISAACLAB_29]
        self.history.append(
            _HistoryEntry(
                base_quat=q_wxyz.copy(),
                base_ang_vel=ang_vel.copy(),
                body_q_rel=q_rel_il.copy(),
                body_dq=dq_il.copy(),
                last_action=self.last_action_isaac.copy(),
            )
        )

        # 2. Replan & cross-fade if locomotion command changed or replan interval reached
        planner_ms = self._maybe_replan()

        # 2b. Snapshot exact reference target consumed by Encoder at current_frame (for zero-lag demo labels)
        ref_body_q_hw_29, ref_root_rpy_vel_3 = self._snapshot_encoder_reference_32()

        # 3. Run Encoder -> Decoder
        tokens, encoder_ms = self._run_encoder()
        raw_action_il, decoder_ms = self._run_decoder(tokens)
        self.last_action_isaac = raw_action_il.copy()

        # 4. Map IsaacLab action -> MuJoCo/hardware joint position targets (exact match to CreatePolicyCommand)
        body_q_target_hw = SONIC_DEFAULT_ANGLES_29 + raw_action_il[ISAACLAB_TO_MUJOCO_29] * SONIC_ACTION_SCALE_29
        if self.has_upper_body_override and self.direct_arm_override:
            body_q_target_hw[15:29] = self.upper_body_q_hw_17[3:17]

        # 5. Advance planner motion cursor (exact match to CurrentFrameAdvancement)
        assert self.current_motion is not None
        self.current_frame = min(self.current_frame + 1, self.current_motion.timesteps - 1)

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "body_q_target_hw_29": body_q_target_hw,
            "ref_body_q_hw_29": ref_body_q_hw_29,
            "ref_root_rpy_vel_3": ref_root_rpy_vel_3,
            "left_hand_target_6": self.left_hand_target_6.copy(),
            "right_hand_target_6": self.right_hand_target_6.copy(),
            "raw_action_isaac_29": raw_action_il,
            "timing_ms": {
                "planner_ms": planner_ms,
                "encoder_ms": encoder_ms,
                "decoder_ms": decoder_ms,
                "total_ms": total_ms,
            },
        }

    def set_body_chunk_32(
        self,
        body_q_hw_seq_29: np.ndarray,
        root_rpy_yawvel_seq_3: np.ndarray,
        *,
        chunk_fps: float = 30.0,
        blend_frames: int = 5,
        max_joint_vel_rad_s: float = 15.0,
    ) -> SonicMotionSequence:
        """Stream a 30 Hz Body-Action-Expert whole-body trajectory into SONIC (`mode_id=0 "g1"`).

        Strictly handles Body Expert outputs (29-DoF joints + 3-D root [roll, pitch, yaw_vel]);
        12-D BrainCo Revo2 finger actions from Hand Action Expert are driven independently.

        Args:
            body_q_hw_seq_29: [H, 29] joint positions in MuJoCo/hardware order
                              (left_leg[6], right_leg[6], waist[3], left_arm[7], right_arm[7]).
            root_rpy_yawvel_seq_3: [H, 3] root [roll (rad), pitch (rad), yaw_vel (rad/s)].
            chunk_fps: VLA prediction frame rate (default 30.0 Hz).
            blend_frames: 50 Hz cross-fade length at chunk boundary (default 5 ticks = 0.10 s).
            max_joint_vel_rad_s: Clamp on finite-difference reference joint velocities for safety.
        """
        q_hw_30 = np.asarray(body_q_hw_seq_29, dtype=np.float64)
        root_30 = np.asarray(root_rpy_yawvel_seq_3, dtype=np.float64)
        if q_hw_30.ndim == 1:
            q_hw_30 = q_hw_30.reshape(1, 29)
        if root_30.ndim == 1:
            root_30 = root_30.reshape(1, 3)
        if q_hw_30.shape[0] != root_30.shape[0] or q_hw_30.shape[1] != 29 or root_30.shape[1] != 3:
            raise ValueError(f"Invalid body chunk shapes: q={q_hw_30.shape}, root={root_30.shape}")

        h = q_hw_30.shape[0]
        dt_src = 1.0 / float(chunk_fps)

        # Anchor chunk start yaw at the currently executed reference cursor yaw (zero unexecuted overshoot)
        if self.current_motion is not None and self.current_motion.timesteps > 0:
            f_cur = min(self.current_frame, self.current_motion.timesteps - 1)
            start_yaw = quat_yaw(self.current_motion.body_quat[f_cur])
        else:
            start_yaw = 0.0

        # Integrate yaw_vel at 30 Hz and construct intrinsic XYZ -> wxyz quaternions (matches sonic_g1_env.py)
        quat_30 = np.empty((h, 4), dtype=np.float64)
        acc_yaw = float(start_yaw)
        for i in range(h):
            if i > 0:
                acc_yaw += float(root_30[i - 1, 2]) * dt_src
            quat_30[i] = euler_xyz_to_quat_wxyz(float(root_30[i, 0]), float(root_30[i, 1]), acc_yaw)

        # Resample 30 Hz -> 50 Hz (ensuring >= 50 frames for 10frame_step5 = 45-tick encoder lookahead)
        control_hz = 1.0 / self.cfg.control_dt
        n50 = max(2, int(round((h - 1) * (control_hz / float(chunk_fps)))) + 1) if h > 1 else 55
        n50_pad = max(n50, 55)

        joint_pos_50 = np.empty((n50_pad, 29), dtype=np.float64)
        body_quat_50 = np.empty((n50_pad, 4), dtype=np.float64)
        body_pos_50 = np.zeros((n50_pad, 3), dtype=np.float64)
        body_pos_50[:, 2] = float(self.cfg.default_height)

        scale = float(chunk_fps) / control_hz
        for f50 in range(n50_pad):
            if h == 1 or f50 >= n50:
                q_mj = q_hw_30[-1]
                bq = quat_30[-1]
            else:
                f_src = f50 * scale
                f0 = min(int(math.floor(f_src)), h - 1)
                f1 = min(f0 + 1, h - 1)
                alpha = f_src - math.floor(f_src)
                q_mj = (1.0 - alpha) * q_hw_30[f0] + alpha * q_hw_30[f1]
                bq = quat_slerp(quat_30[f0], quat_30[f1], alpha)
            joint_pos_50[f50] = q_mj[MUJOCO_TO_ISAACLAB_29]
            body_quat_50[f50] = bq

        # Smooth cross-fade from currently playing trajectory over `blend_frames` 50 Hz ticks
        if blend_frames > 0 and self.current_motion is not None and self.current_motion.timesteps > 0:
            old_m = self.current_motion
            t_old = old_m.timesteps
            n_blend = min(blend_frames, n50_pad)
            for f in range(n_blend):
                w_new = (f + 1) / float(n_blend + 1)
                f_old = min(self.current_frame + f, t_old - 1)
                joint_pos_50[f] = (1.0 - w_new) * old_m.joint_pos[f_old] + w_new * joint_pos_50[f]
                body_quat_50[f] = quat_slerp(old_m.body_quat[f_old], body_quat_50[f], w_new)

        joint_vel_50 = np.zeros_like(joint_pos_50)
        joint_vel_50[:-1] = np.clip(
            (joint_pos_50[1:] - joint_pos_50[:-1]) * control_hz,
            -max_joint_vel_rad_s,
            max_joint_vel_rad_s,
        )
        joint_vel_50[-1] = joint_vel_50[-2]

        seq = SonicMotionSequence(
            timesteps=n50_pad,
            body_pos=body_pos_50,
            body_quat=body_quat_50,
            joint_pos=joint_pos_50,
            joint_vel=joint_vel_50,
        )
        self.current_motion = seq
        # Save unmodified base 6-D wrist targets in canonical [L_r,L_p,L_y,R_r,R_p,R_y] order
        self._wrist_il_idx_6 = np.array([23, 25, 27, 24, 26, 28], dtype=np.int64)
        self._base_wrist_il_50 = joint_pos_50[:, self._wrist_il_idx_6].copy()
        self._chunk_max_joint_vel_rad_s = float(max_joint_vel_rad_s)
        self.current_frame = 0
        self.stream_mode = True
        self.has_upper_body_override = False
        self.direct_arm_override = False
        return seq

    def get_current_ref_wrist_hw6(self) -> np.ndarray:
        """Return unmodified base VLA reference 6-D dual-wrist angles `[L_r, L_p, L_y, R_r, R_p, R_y]`."""
        if getattr(self, "_base_wrist_il_50", None) is not None:
            f0 = min(self.current_frame, self._base_wrist_il_50.shape[0] - 1)
            return self._base_wrist_il_50[f0].astype(np.float32).copy()
        assert self.current_motion is not None
        f0 = min(self.current_frame, self.current_motion.timesteps - 1)
        idx = np.array([23, 25, 27, 24, 26, 28], dtype=np.int64)
        return self.current_motion.joint_pos[f0, idx].astype(np.float32).copy()

    def apply_wrist_residual_hw6(self, delta_wrist_hw_6: np.ndarray) -> None:
        """Apply 6-D dual-wrist offset `[L_r, L_p, L_y, R_r, R_p, R_y]` onto the active SONIC motion
        lookahead horizon (`f_cur:`) and refresh finite-difference joint velocities cleanly."""
        if self.current_motion is None or getattr(self, "_base_wrist_il_50", None) is None:
            return
        delta = np.asarray(delta_wrist_hw_6, dtype=np.float64).reshape(6)
        t_len = self.current_motion.timesteps
        f0 = min(self.current_frame, t_len - 1)
        idx = self._wrist_il_idx_6
        self.current_motion.joint_pos[f0:, idx] = self._base_wrist_il_50[f0:] + delta[None, :]
        control_hz = 1.0 / self.cfg.control_dt
        vmax = float(getattr(self, "_chunk_max_joint_vel_rad_s", 4.5))
        if t_len >= 2:
            jp_w = self.current_motion.joint_pos[:, idx]
            jv_w = np.zeros_like(jp_w)
            jv_w[:-1] = np.clip((jp_w[1:] - jp_w[:-1]) * control_hz, -vmax, vmax)
            jv_w[-1] = jv_w[-2]
            self.current_motion.joint_vel[:, idx] = jv_w

    def step_vla_action_44(
        self,
        action_44: np.ndarray,
        base_quat_wxyz: np.ndarray,
        base_ang_vel_b: np.ndarray,
        body_q_hw_29: np.ndarray,
        body_dq_hw_29: np.ndarray,
        root_vel_deadzone: float = 0.05,
    ) -> dict[str, Any]:
        """Direct 44-D VLA action entry point (ready for Phase 4 data collection & Phase 5 OpenHLM):
        - action_44[41:44] interpreted as [vx_local, vy_local, vyaw_rad_s] -> planner locomotion command
        - body_29[12:29] (waist + both arms) -> SONIC upper-body 17-DoF override
        - left_hand_6 / right_hand_6 -> BrainCo Revo2 12 active channels
        """
        unpacked = unpack_vla_action(action_44)
        body_29 = unpacked["body_q_29"]
        vx, vy, vyaw = [float(x) for x in unpacked["root_rpy_vel_3"]]

        self._vla_facing_yaw += vyaw * self.cfg.control_dt
        cy, sy = math.cos(self._vla_facing_yaw), math.sin(self._vla_facing_yaw)
        facing = np.array([cy, sy, 0.0], dtype=np.float64)
        speed = math.hypot(vx, vy)
        if speed > root_vel_deadzone:
            # Rotate body-local [vx, vy] into planner frame by _vla_facing_yaw
            mx = cy * vx - sy * vy
            my = sy * vx + cy * vy
            mode = LocomotionMode.SLOW_WALK if speed <= 0.8 else LocomotionMode.WALK
            self.set_locomotion_command(
                mode=mode,
                movement_direction=(mx, my, 0.0),
                facing_direction=facing,
                speed=max(0.2, min(speed, 1.5)),
            )
        else:
            self.set_locomotion_command(
                mode=LocomotionMode.IDLE,
                movement_direction=(0.0, 0.0, 0.0),
                facing_direction=facing,
                speed=-1.0,
            )

        self.set_upper_body_target(upper_q_hw_17=body_29[12:29])
        self.set_hand_targets(unpacked["left_hand_q_6"], unpacked["right_hand_q_6"])
        return self.step(base_quat_wxyz, base_ang_vel_b, body_q_hw_29, body_dq_hw_29)

    def get_reference_action_44_components(self) -> dict[str, np.ndarray]:
        """Return OpenHLM-aligned reference command at the current planner cursor:
        - ref_body_q_hw_29: 29-DoF whole-body target joint positions (MuJoCo order),
          merging lower body from planner with upper-body 17-DoF override when active.
        - ref_root_rpy_vel_3: [ref_roll, ref_pitch, ref_yaw_vel] matching OpenHLM action_body[0:3].
        - left_hand_6 / right_hand_6: 6-DoF active Revo2 hand commands (Stark order).
        """
        assert self.current_motion is not None
        T = self.current_motion.timesteps
        f0 = min(self.current_frame, T - 1)
        f1 = min(self.current_frame + 1, T - 1)

        q_il = self.current_motion.joint_pos[f0].copy()
        if self.has_upper_body_override:
            q_il[UPPER_BODY_ISAACLAB_IDX_17] = self.upper_body_q_il_17
        ref_body_hw_29 = q_il[ISAACLAB_TO_MUJOCO_29]

        apply_dh = self._compute_apply_delta_heading()
        q0 = quat_mul(apply_dh, self.current_motion.body_quat[f0])
        q1 = quat_mul(apply_dh, self.current_motion.body_quat[f1])
        rpy0 = quat_to_euler_rpy(q0)
        rpy1 = quat_to_euler_rpy(q1)
        dyaw = math.atan2(math.sin(rpy1[2] - rpy0[2]), math.cos(rpy1[2] - rpy0[2]))
        ref_yaw_vel = dyaw / self.cfg.control_dt
        ref_root_3 = np.array([rpy0[0], rpy0[1], ref_yaw_vel], dtype=np.float32)

        return {
            "body_q_29": ref_body_hw_29.astype(np.float32),
            "left_hand_q_6": self.left_hand_target_6.astype(np.float32),
            "right_hand_q_6": self.right_hand_target_6.astype(np.float32),
            "root_rpy_vel_3": ref_root_3,
        }
