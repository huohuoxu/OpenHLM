"""
Canonical 46-D state/action layout, grasp-intent openness proxy, root kinematics,
and U8 44-D / 54-D contract adapters for Unitree G1 + BrainCo Revo2 dual-expert VLA.

46-D Dual-Expert Layout (OpenHLM-compatible 34-D Body prefix + 12-D BrainCo Hand suffix):
  [0:7]   left_arm (7, rad: shoulder_pitch/roll/yaw, elbow, wrist_roll/pitch/yaw)
  [7]     left_grasp_open_proxy (1, [0, 1]: 1.0 = open, 0.0 = closed; OpenHLM polarity)
  [8:15]  right_arm (7, rad: shoulder_pitch/roll/yaw, elbow, wrist_roll/pitch/yaw)
  [15]    right_grasp_open_proxy (1, [0, 1]: 1.0 = open, 0.0 = closed; OpenHLM polarity)
  [16:22] left_leg (6, rad: hip_pitch/roll/yaw, knee, ankle_pitch/roll)
  [22:28] right_leg (6, rad: hip_pitch/roll/yaw, knee, ankle_pitch/roll)
  [28:31] waist (3, rad: yaw, roll, pitch)
  [31:34] root (3: roll [rad], pitch [rad], yaw_angular_velocity [rad/s])
  [34:40] left_hand (6, Stark normalized [0=open, 1=closed]: thumb_oc, thumb_lat, index, middle, ring, little)
  [40:46] right_hand (6, Stark normalized [0=open, 1=closed]: thumb_oc, thumb_lat, index, middle, ring, little)

Optional tactile tail (when include_tactile=True, 56-D observation state):
  [46:51] left_tactile_5 (thumb, index, middle, ring, pinky normal force norm in [0, 1])
  [51:56] right_tactile_5 (thumb, index, middle, ring, pinky normal force norm in [0, 1])
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

BODY_DIM = 34
HAND_DIM = 12
TOTAL_DIM = 46
TACTILE_DIM = 10
TOTAL_WITH_TACTILE_DIM = 56

LEFT_ARM_SLICE = slice(0, 7)
GRIP_L_IDX = 7
RIGHT_ARM_SLICE = slice(8, 15)
GRIP_R_IDX = 15
LEFT_LEG_SLICE = slice(16, 22)
RIGHT_LEG_SLICE = slice(22, 28)
WAIST_SLICE = slice(28, 31)
ROOT_SLICE = slice(31, 34)
LOWER_WAIST_ROOT_SLICE = slice(16, 34)  # 18 dims padded & masked on Tabletop datasets

LEFT_HAND_SLICE = slice(34, 40)
RIGHT_HAND_SLICE = slice(40, 46)
HAND_SLICE = slice(34, 46)
TACTILE_SLICE = slice(46, 56)

STARK_HAND_CHANNEL_NAMES_6 = (
    "thumb_oc",
    "thumb_lat",
    "index",
    "middle",
    "ring",
    "little",
)

# Exclude [1] thumb_lat (opposition pre-shaping angle, locked to 0.8 in WBT VR trigger demos).
# Only use the 5 flexion/extension channels: thumb_oc, index, middle, ring, little.
FLEX_CHANNEL_IDXS = (0, 2, 3, 4, 5)
FLEX_WEIGHTS = np.array([0.25, 0.25, 0.20, 0.15, 0.15], dtype=np.float32)

# Exact SONIC default standing angles in MuJoCo/hardware order (aligned with isaac_sim4OpenHLM)
SONIC_DEFAULT_LEFT_LEG_6 = np.array([-0.312, 0.0, 0.0, 0.669, -0.363, 0.0], dtype=np.float32)
SONIC_DEFAULT_RIGHT_LEG_6 = np.array([-0.312, 0.0, 0.0, 0.669, -0.363, 0.0], dtype=np.float32)
SONIC_DEFAULT_WAIST_3 = np.array([0.0, 0.0, 0.0], dtype=np.float32)
SONIC_DEFAULT_ROOT_3 = np.array([0.0, 0.0, 0.0], dtype=np.float32)

SONIC_STANDING_LOWER_WAIST_ROOT_18 = np.concatenate(
    [
        SONIC_DEFAULT_LEFT_LEG_6,
        SONIC_DEFAULT_RIGHT_LEG_6,
        SONIC_DEFAULT_WAIST_3,
        SONIC_DEFAULT_ROOT_3,
    ]
).astype(np.float32)

# Per-sample 46-D action loss masks
MASK_WBT_46 = np.ones(TOTAL_DIM, dtype=np.float32)
MASK_TABLETOP_46 = np.ones(TOTAL_DIM, dtype=np.float32)
MASK_TABLETOP_46[LOWER_WAIST_ROOT_SLICE] = 0.0


def grasp_open_ratio(
    hand6: np.ndarray,
    low: np.ndarray | float = 0.0,
    high: np.ndarray | float = 0.8,
) -> np.ndarray:
    """Compute OpenHLM-compatible grasp openness proxy in [0, 1] (1.0 = open, 0.0 = closed).

    Args:
        hand6: Array of shape [..., 6] in Stark normalized units (0.0 = open, 1.0 = closed).
        low: Effective open lower bound for the 5 flexion channels (default 0.0).
        high: Effective closed upper bound for the 5 flexion channels (default 0.8, matching
            WBT full trigger closure and firm Tabletop grasp threshold).
    Returns:
        Openness scalar array of shape [...] in [0.0, 1.0].
    """
    arr = np.asarray(hand6, dtype=np.float32)
    if arr.shape[-1] != 6:
        raise ValueError(f"Expected hand6 last dim == 6, got shape {arr.shape}")
    flex = arr[..., list(FLEX_CHANNEL_IDXS)]
    denom = np.maximum(np.asarray(high, dtype=np.float32) - np.asarray(low, dtype=np.float32), 1e-6)
    c = np.clip((flex - np.asarray(low, dtype=np.float32)) / denom, 0.0, 1.0)
    closure = np.sum(c * FLEX_WEIGHTS, axis=-1)
    return np.clip(1.0 - closure, 0.0, 1.0).astype(np.float32)


def quat_xyzw_to_euler_xyz(quats_xyzw: np.ndarray) -> np.ndarray:
    """Convert quaternion(s) [..., 4] in (qx, qy, qz, qw) format to intrinsic XYZ Euler angles (roll, pitch, yaw).

    Matches `_quat_wxyz_to_euler_xyz` in `sonic_g1_env.py` (`R.from_quat(xyzw).as_euler("xyz", degrees=False)`).
    """
    q = np.asarray(quats_xyzw, dtype=np.float64)
    orig_shape = q.shape[:-1]
    q_flat = q.reshape(-1, 4)
    norms = np.linalg.norm(q_flat, axis=-1, keepdims=True)
    q_flat = np.where(norms > 1e-8, q_flat / np.maximum(norms, 1e-8), np.array([0.0, 0.0, 0.0, 1.0]))
    eulers = R.from_quat(q_flat).as_euler("xyz", degrees=False)
    return eulers.reshape(*orig_shape, 3).astype(np.float32)


def compute_root_rpy_yawvel_seq(quats_xyzw: np.ndarray, fps: float = 30.0) -> np.ndarray:
    """Convert an episode sequence of base quaternions [T, 4] (qx, qy, qz, qw) to [T, 3] (roll, pitch, yaw_vel).

    Follows the exact `sonic_g1_env.get_observation()` convention:
      - roll = euler_xyz[:, 0]
      - pitch = euler_xyz[:, 1]
      - yaw_vel[0] = 0.0; yaw_vel[t] = wrap_to_pi(yaw[t] - yaw[t-1]) * fps for t >= 1
    """
    eulers = quat_xyzw_to_euler_xyz(quats_xyzw)  # [T, 3]
    roll = eulers[:, 0]
    pitch = eulers[:, 1]
    yaw = eulers[:, 2].astype(np.float64)
    yaw_vel = np.zeros_like(roll, dtype=np.float32)
    if len(yaw) > 1:
        delta_yaw = yaw[1:] - yaw[:-1]
        delta_yaw = (delta_yaw + np.pi) % (2.0 * np.pi) - np.pi
        yaw_vel[1:] = (delta_yaw * float(fps)).astype(np.float32)
    return np.stack([roll, pitch, yaw_vel], axis=-1).astype(np.float32)


def permute_arm_yrp_to_rpy(arm7: np.ndarray) -> np.ndarray:
    """Reorder arm wrist joints from [..., yaw, roll, pitch] (indices 4,5,6) to hardware [..., roll, pitch, yaw]."""
    a = np.asarray(arm7, dtype=np.float32)
    return a[..., [0, 1, 2, 3, 5, 6, 4]]


def assemble_wbt_frame_46(
    left_arm_7: np.ndarray,
    right_arm_7: np.ndarray,
    left_leg_6: np.ndarray,
    right_leg_6: np.ndarray,
    waist_3: np.ndarray,
    root_3: np.ndarray,
    hand_12: np.ndarray,
    *,
    hand_low: float = 0.0,
    hand_high: float = 0.8,
) -> np.ndarray:
    """Pack WBT components [T, ...] or [...] into the canonical 46-D vector."""
    lh = np.asarray(hand_12, dtype=np.float32)[..., 0:6]
    rh = np.asarray(hand_12, dtype=np.float32)[..., 6:12]
    gl = grasp_open_ratio(lh, low=hand_low, high=hand_high)[..., None]
    gr = grasp_open_ratio(rh, low=hand_low, high=hand_high)[..., None]
    return np.concatenate(
        [
            np.asarray(left_arm_7, dtype=np.float32),
            gl,
            np.asarray(right_arm_7, dtype=np.float32),
            gr,
            np.asarray(left_leg_6, dtype=np.float32),
            np.asarray(right_leg_6, dtype=np.float32),
            np.asarray(waist_3, dtype=np.float32),
            np.asarray(root_3, dtype=np.float32),
            lh,
            rh,
        ],
        axis=-1,
    ).astype(np.float32)


def assemble_tabletop_26_to_46(
    vec_26: np.ndarray,
    *,
    hand_low: float = 0.0,
    hand_high: float = 0.8,
) -> np.ndarray:
    """Convert Tabletop 26-D [left_arm(7), right_arm(7), left_hand(6), right_hand(6)] into 46-D
    using SONIC default standing angles for legs/waist and [0, 0, 0] for root.
    """
    v = np.asarray(vec_26, dtype=np.float32)
    if v.shape[-1] != 26:
        raise ValueError(f"Expected 26-D tabletop vector, got shape {v.shape}")
    lead_shape = v.shape[:-1]
    left_arm = v[..., 0:7]
    right_arm = v[..., 7:14]
    lh = v[..., 14:20]
    rh = v[..., 20:26]
    gl = grasp_open_ratio(lh, low=hand_low, high=hand_high)[..., None]
    gr = grasp_open_ratio(rh, low=hand_low, high=hand_high)[..., None]
    standing = np.broadcast_to(SONIC_STANDING_LOWER_WAIST_ROOT_18, (*lead_shape, 18))
    return np.concatenate([left_arm, gl, right_arm, gr, standing, lh, rh], axis=-1).astype(np.float32)


def action46_to_u8_44(action_46: np.ndarray) -> np.ndarray:
    """Convert 46-D dual-expert output [..., 46] to isaac_sim4OpenHLM 44-D contract [..., 44],
    discarding grasp proxies at indices 7 and 15.

    Output 44-D layout:
      [0:7]   left_arm (7)
      [7:13]  left_hand_revo2 (6)
      [13:20] right_arm (7)
      [20:26] right_hand_revo2 (6)
      [26:32] left_leg (6)
      [32:38] right_leg (6)
      [38:41] waist (3)
      [41:44] root (3)
    """
    a = np.asarray(action_46, dtype=np.float32)
    if a.shape[-1] < TOTAL_DIM:
        raise ValueError(f"Expected at least {TOTAL_DIM} dims, got {a.shape}")
    return np.concatenate(
        [
            a[..., LEFT_ARM_SLICE],    # 0:7
            a[..., LEFT_HAND_SLICE],   # 7:13
            a[..., RIGHT_ARM_SLICE],   # 13:20
            a[..., RIGHT_HAND_SLICE],  # 20:26
            a[..., LEFT_LEG_SLICE],    # 26:32
            a[..., RIGHT_LEG_SLICE],   # 32:38
            a[..., WAIST_SLICE],       # 38:41
            a[..., ROOT_SLICE],        # 41:44
        ],
        axis=-1,
    ).astype(np.float32)


def state_u8_to_dual46(
    state_44_or_54: np.ndarray,
    *,
    hand_low: float = 0.0,
    hand_high: float = 0.8,
) -> np.ndarray:
    """Convert isaac_sim4OpenHLM 44-D (or 54-D with tactile) state to 46-D (or 56-D with tactile) dual-expert state."""
    s = np.asarray(state_44_or_54, dtype=np.float32)
    d = s.shape[-1]
    if d not in (44, 54):
        raise ValueError(f"Expected 44-D or 54-D U8 state, got shape {s.shape}")
    left_arm = s[..., 0:7]
    lh = s[..., 7:13]
    right_arm = s[..., 13:20]
    rh = s[..., 20:26]
    lower_waist_root = s[..., 26:44]
    gl = grasp_open_ratio(lh, low=hand_low, high=hand_high)[..., None]
    gr = grasp_open_ratio(rh, low=hand_low, high=hand_high)[..., None]
    base_46 = np.concatenate([left_arm, gl, right_arm, gr, lower_waist_root, lh, rh], axis=-1)
    if d == 54:
        return np.concatenate([base_46, s[..., 44:54]], axis=-1).astype(np.float32)
    return base_46.astype(np.float32)
