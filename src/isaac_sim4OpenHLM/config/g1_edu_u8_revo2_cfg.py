"""Isaac Lab 6.1.17 robot configuration, SONIC policy constants, and unified 44-D / 54-D VLA interface contract
for Unitree G1 EDU U8 (29-DoF silver-gray) + BrainCo Revo2 tactile dexterous hands
(2 x 6 active channels driving 22 finger joints + 10 fingertip tactile sensors)
+ Head & Inward Wrist Cameras.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg

# ---------------------------------------------------------------------------
# Asset & pre-installed SONIC model paths on .172
# ---------------------------------------------------------------------------
G1_EDU_U8_REVO2_USD_PATH = (
    "/home/daji/users/xuyan/my_project/G1/OpenHLM/src/isaac_sim4OpenHLM/"
    "assets/g1_29dof_rev_1_0_revo2/g1_edu_u8_revo2.usda"
)

SONIC_DEPLOY_ROOT = (
    "/home/daji/users/xuyan/my_project/G1/GR00T-WholeBodyControl/gear_sonic_deploy"
)

# ---------------------------------------------------------------------------
# Canonical joint & sensor lists (aligned with GR00T-WholeBodyControl / Stark SDK)
# ---------------------------------------------------------------------------
# MuJoCo / hardware / URDF ordering (29-DoF)
BODY_JOINT_NAMES_29 = [
    # Left leg (6)
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    # Right leg (6)
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    # Waist (3)
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    # Left arm (7)
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    # Right arm (7)
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# Exact SONIC mapping arrays from gear_sonic_deploy/include/policy_parameters.hpp
ISAACLAB_TO_MUJOCO_29 = np.array(
    [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28],
    dtype=np.int64,
)
MUJOCO_TO_ISAACLAB_29 = np.array(
    [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28],
    dtype=np.int64,
)
ISAACLAB_JOINT_NAMES_29 = [BODY_JOINT_NAMES_29[i] for i in MUJOCO_TO_ISAACLAB_29]

# Upper body (3 waist + 7 left arm + 7 right arm = 17 DoF)
UPPER_BODY_ISAACLAB_IDX_17 = np.array(
    [2, 5, 8, 11, 12, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28], dtype=np.int64
)
UPPER_BODY_MUJOCO_IN_ISAACLAB_ORDER_17 = np.array(
    [12, 13, 14, 15, 22, 16, 23, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28], dtype=np.int64
)
LOWER_BODY_MUJOCO_IN_ISAACLAB_IDX_12 = np.array(
    [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18], dtype=np.int64
)
WRIST_ISAACLAB_IDX_6 = np.array([23, 24, 25, 26, 27, 28], dtype=np.int64)

# Stark SDK 6-channel canonical order per hand:
# [thumb_flex, thumb_aux(abduct), index, middle, ring, pinky]
LEFT_HAND_ACTIVE_JOINTS_6 = [
    "left_thumb_proximal_joint",
    "left_thumb_metacarpal_joint",
    "left_index_proximal_joint",
    "left_middle_proximal_joint",
    "left_ring_proximal_joint",
    "left_pinky_proximal_joint",
]

RIGHT_HAND_ACTIVE_JOINTS_6 = [
    "right_thumb_proximal_joint",
    "right_thumb_metacarpal_joint",
    "right_index_proximal_joint",
    "right_middle_proximal_joint",
    "right_ring_proximal_joint",
    "right_pinky_proximal_joint",
]

HAND_MIMIC_RATIOS = {
    "left_thumb_distal_joint": ("left_thumb_proximal_joint", 1.0945),
    "left_index_distal_joint": ("left_index_proximal_joint", 1.131),
    "left_middle_distal_joint": ("left_middle_proximal_joint", 1.267),
    "left_ring_distal_joint": ("left_ring_proximal_joint", 1.252),
    "left_pinky_distal_joint": ("left_pinky_proximal_joint", 1.271),
    "right_thumb_distal_joint": ("right_thumb_proximal_joint", 1.0945),
    "right_index_distal_joint": ("right_index_proximal_joint", 1.131),
    "right_middle_distal_joint": ("right_middle_proximal_joint", 1.267),
    "right_ring_distal_joint": ("right_ring_proximal_joint", 1.252),
    "right_pinky_distal_joint": ("right_pinky_proximal_joint", 1.271),
}

TACTILE_LINK_NAMES_10 = [
    "left_thumb_touch_link",
    "left_index_touch_link",
    "left_middle_touch_link",
    "left_ring_touch_link",
    "left_pinky_touch_link",
    "right_thumb_touch_link",
    "right_index_touch_link",
    "right_middle_touch_link",
    "right_ring_touch_link",
    "right_pinky_touch_link",
]

REVO2_UPPER_LIMITS_RAD = np.array([1.04720, 1.55334, 1.41, 1.41, 1.41, 1.41], dtype=np.float32)

# ---------------------------------------------------------------------------
# Unified 44-D Action / 44-D or 54-D (toggleable 10-D tactile) State Contract
# ---------------------------------------------------------------------------
# Layout preserves OpenPI / pi0.5 arm-first locality while adding 6-DoF hands:
#   [0:7]   left_arm (7)
#   [7:13]  left_hand_revo2 (6, Stark order)
#   [13:20] right_arm (7)
#   [20:26] right_hand_revo2 (6, Stark order)
#   [26:32] left_leg (6)
#   [32:38] right_leg (6)
#   [38:41] waist (3)
#   [41:44] root (3: roll, pitch, yaw_vel OR vx, vy, vyaw)
# Optional tactile tail (when include_tactile=True):
#   [44:49] left_tactile_5  (thumb, index, middle, ring, pinky normal force norm)
#   [49:54] right_tactile_5 (thumb, index, middle, ring, pinky normal force norm)
@dataclass
class G1EduU8VLAInterfaceCfg:
    include_tactile: bool = True
    action_dim: int = 44
    tactile_force_scale_n: float = 10.0  # normalizes [0, 10 N] -> [0, 1]

    @property
    def state_dim(self) -> int:
        return 54 if self.include_tactile else 44


def pack_vla_state(
    body_q_29: np.ndarray,
    left_hand_q_6: np.ndarray,
    right_hand_q_6: np.ndarray,
    root_rpy_vel_3: np.ndarray,
    tactile_forces_10: np.ndarray | None = None,
    cfg: G1EduU8VLAInterfaceCfg | None = None,
) -> np.ndarray:
    """Pack robot proprioception (+ optional 10-D fingertip tactile) into 44-D or 54-D vector."""
    cfg = cfg or G1EduU8VLAInterfaceCfg()
    body = np.asarray(body_q_29, dtype=np.float32).reshape(29)
    lh = np.asarray(left_hand_q_6, dtype=np.float32).reshape(6)
    rh = np.asarray(right_hand_q_6, dtype=np.float32).reshape(6)
    root = np.asarray(root_rpy_vel_3, dtype=np.float32).reshape(3)

    # body order: left_leg[0:6], right_leg[6:12], waist[12:15], left_arm[15:22], right_arm[22:29]
    base_44 = np.concatenate([
        body[15:22],  # 0:7   left_arm
        lh,           # 7:13  left_hand (6)
        body[22:29],  # 13:20 right_arm
        rh,           # 20:26 right_hand (6)
        body[0:6],    # 26:32 left_leg
        body[6:12],   # 32:38 right_leg
        body[12:15],  # 38:41 waist
        root,         # 41:44 root (3)
    ])
    if not cfg.include_tactile:
        return base_44
    if tactile_forces_10 is None:
        tactile = np.zeros(10, dtype=np.float32)
    else:
        tactile = np.clip(
            np.asarray(tactile_forces_10, dtype=np.float32).reshape(10) / cfg.tactile_force_scale_n,
            0.0,
            1.0,
        )
    return np.concatenate([base_44, tactile])


def unpack_vla_action(action_44: np.ndarray) -> dict[str, np.ndarray]:
    """Unpack 44-D VLA action into 29-D body target (MuJoCo order), 6-D left/right hand targets, and 3-D root."""
    a = np.asarray(action_44, dtype=np.float32).reshape(44)
    body_29 = np.concatenate([a[26:32], a[32:38], a[38:41], a[0:7], a[13:20]])
    return {
        "body_q_29": body_29,
        "left_hand_q_6": a[7:13],
        "right_hand_q_6": a[20:26],
        "root_rpy_vel_3": a[41:44],
    }


# ---------------------------------------------------------------------------
# Exact SONIC PID Gains, Default Angles, & Action Scales (policy_parameters.hpp & g1.py)
# ---------------------------------------------------------------------------
ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425
NATURAL_FREQ = 10.0 * 2.0 * 3.1415926535
DAMPING_RATIO = 2.0

STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_4010 = ARMATURE_4010 * NATURAL_FREQ**2

DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_4010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ

EFFORT_LIMIT_5020 = 25.0
EFFORT_LIMIT_7520_14 = 88.0
EFFORT_LIMIT_7520_22 = 139.0
EFFORT_LIMIT_4010 = 5.0

# Exact SONIC default standing angles in MuJoCo / hardware order (29)
SONIC_DEFAULT_ANGLES_29 = np.array(
    [
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,  # left leg
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,  # right leg
        0.0, 0.0, 0.0,                          # waist
        0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,     # left arm
        0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,    # right arm
    ],
    dtype=np.float64,
)

# Exact SONIC action scales in MuJoCo / hardware order (29)
SONIC_ACTION_SCALE_29 = np.array(
    [
        0.25 * EFFORT_LIMIT_7520_22 / STIFFNESS_7520_22,  # left_hip_pitch
        0.25 * EFFORT_LIMIT_7520_22 / STIFFNESS_7520_22,  # left_hip_roll
        0.25 * EFFORT_LIMIT_7520_14 / STIFFNESS_7520_14,  # left_hip_yaw
        0.25 * EFFORT_LIMIT_7520_22 / STIFFNESS_7520_22,  # left_knee
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # left_ankle_pitch
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # left_ankle_roll
        0.25 * EFFORT_LIMIT_7520_22 / STIFFNESS_7520_22,  # right_hip_pitch
        0.25 * EFFORT_LIMIT_7520_22 / STIFFNESS_7520_22,  # right_hip_roll
        0.25 * EFFORT_LIMIT_7520_14 / STIFFNESS_7520_14,  # right_hip_yaw
        0.25 * EFFORT_LIMIT_7520_22 / STIFFNESS_7520_22,  # right_knee
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # right_ankle_pitch
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # right_ankle_roll
        0.25 * EFFORT_LIMIT_7520_14 / STIFFNESS_7520_14,  # waist_yaw
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # waist_roll
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # waist_pitch
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # left_shoulder_pitch
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # left_shoulder_roll
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # left_shoulder_yaw
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # left_elbow
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # left_wrist_roll
        0.25 * EFFORT_LIMIT_4010 / STIFFNESS_4010,        # left_wrist_pitch
        0.25 * EFFORT_LIMIT_4010 / STIFFNESS_4010,        # left_wrist_yaw
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # right_shoulder_pitch
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # right_shoulder_roll
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # right_shoulder_yaw
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # right_elbow
        0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,        # right_wrist_roll
        0.25 * EFFORT_LIMIT_4010 / STIFFNESS_4010,        # right_wrist_pitch
        0.25 * EFFORT_LIMIT_4010 / STIFFNESS_4010,        # right_wrist_yaw
    ],
    dtype=np.float64,
)

G1_EDU_U8_REVO2_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=G1_EDU_U8_REVO2_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.76),
        joint_pos={
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": 0.6,
            "left_shoulder_pitch_joint": 0.2,
            "right_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            ".*_thumb_.*_joint": 0.0,
            ".*_(index|middle|ring|pinky)_.*_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
            ],
            effort_limit_sim={
                ".*_hip_yaw_joint": 88.0,
                ".*_hip_roll_joint": 139.0,
                ".*_hip_pitch_joint": 139.0,
                ".*_knee_joint": 139.0,
            },
            velocity_limit_sim={
                ".*_hip_yaw_joint": 32.0,
                ".*_hip_roll_joint": 20.0,
                ".*_hip_pitch_joint": 20.0,
                ".*_knee_joint": 20.0,
            },
            stiffness={
                ".*_hip_pitch_joint": STIFFNESS_7520_22,
                ".*_hip_roll_joint": STIFFNESS_7520_22,
                ".*_hip_yaw_joint": STIFFNESS_7520_14,
                ".*_knee_joint": STIFFNESS_7520_22,
            },
            damping={
                ".*_hip_pitch_joint": DAMPING_7520_22,
                ".*_hip_roll_joint": DAMPING_7520_22,
                ".*_hip_yaw_joint": DAMPING_7520_14,
                ".*_knee_joint": DAMPING_7520_22,
            },
            armature={
                ".*_hip_pitch_joint": ARMATURE_7520_22,
                ".*_hip_roll_joint": ARMATURE_7520_22,
                ".*_hip_yaw_joint": ARMATURE_7520_14,
                ".*_knee_joint": ARMATURE_7520_22,
            },
        ),
        "feet": ImplicitActuatorCfg(
            effort_limit_sim=50.0,
            velocity_limit_sim=37.0,
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            stiffness=2.0 * STIFFNESS_5020,
            damping=2.0 * DAMPING_5020,
            armature=2.0 * ARMATURE_5020,
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
            effort_limit_sim={"waist_yaw_joint": 88.0, "waist_roll_joint": 50.0, "waist_pitch_joint": 50.0},
            velocity_limit_sim={"waist_yaw_joint": 32.0, "waist_roll_joint": 37.0, "waist_pitch_joint": 37.0},
            stiffness={
                "waist_yaw_joint": STIFFNESS_7520_14,
                "waist_roll_joint": 2.0 * STIFFNESS_5020,
                "waist_pitch_joint": 2.0 * STIFFNESS_5020,
            },
            damping={
                "waist_yaw_joint": DAMPING_7520_14,
                "waist_roll_joint": 2.0 * DAMPING_5020,
                "waist_pitch_joint": 2.0 * DAMPING_5020,
            },
            armature={
                "waist_yaw_joint": ARMATURE_7520_14,
                "waist_roll_joint": 2.0 * ARMATURE_5020,
                "waist_pitch_joint": 2.0 * ARMATURE_5020,
            },
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
                ".*_wrist_pitch_joint",
                ".*_wrist_yaw_joint",
            ],
            effort_limit_sim={
                ".*_shoulder_.*_joint": 25.0,
                ".*_elbow_joint": 25.0,
                ".*_wrist_roll_joint": 25.0,
                ".*_wrist_pitch_joint": 5.0,
                ".*_wrist_yaw_joint": 5.0,
            },
            velocity_limit_sim={
                ".*_shoulder_.*_joint": 37.0,
                ".*_elbow_joint": 37.0,
                ".*_wrist_roll_joint": 37.0,
                ".*_wrist_pitch_joint": 22.0,
                ".*_wrist_yaw_joint": 22.0,
            },
            stiffness={
                ".*_shoulder_.*_joint": STIFFNESS_5020,
                ".*_elbow_joint": STIFFNESS_5020,
                ".*_wrist_roll_joint": STIFFNESS_5020,
                ".*_wrist_pitch_joint": STIFFNESS_4010,
                ".*_wrist_yaw_joint": STIFFNESS_4010,
            },
            damping={
                ".*_shoulder_.*_joint": DAMPING_5020,
                ".*_elbow_joint": DAMPING_5020,
                ".*_wrist_roll_joint": DAMPING_5020,
                ".*_wrist_pitch_joint": DAMPING_4010,
                ".*_wrist_yaw_joint": DAMPING_4010,
            },
            armature={
                ".*_shoulder_.*_joint": ARMATURE_5020,
                ".*_elbow_joint": ARMATURE_5020,
                ".*_wrist_roll_joint": ARMATURE_5020,
                ".*_wrist_pitch_joint": ARMATURE_4010,
                ".*_wrist_yaw_joint": ARMATURE_4010,
            },
        ),
        "revo2_hands_active": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_thumb_proximal_joint",
                ".*_thumb_metacarpal_joint",
                ".*_index_proximal_joint",
                ".*_middle_proximal_joint",
                ".*_ring_proximal_joint",
                ".*_pinky_proximal_joint",
            ],
            effort_limit_sim={
                ".*_thumb_proximal_joint": 1.1,
                ".*_thumb_metacarpal_joint": 0.8,
                ".*_(index|middle|ring|pinky)_proximal_joint": 2.0,
            },
            velocity_limit_sim=10.0,
            stiffness=4.0,
            damping=0.22,
            armature=0.003,
        ),
        "revo2_hands_mimic": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_thumb_distal_joint",
                ".*_index_distal_joint",
                ".*_middle_distal_joint",
                ".*_ring_distal_joint",
                ".*_pinky_distal_joint",
            ],
            effort_limit_sim=2.0,
            velocity_limit_sim=10.0,
            stiffness=0.0,
            damping=0.05,
            armature=0.0015,
        ),
    },
)


def make_camera_cfgs(
    robot_prim_prefix: str = "{ENV_REGEX_NS}/Robot",
    width: int = 480,
    height: int = 360,
    head_width: int | None = None,
    head_height: int | None = None,
) -> dict[str, CameraCfg]:
    """Attach Isaac Lab CameraCfgs directly to the 3 pre-calibrated USD cameras inside g1_edu_u8_revo2.usda.

    `head_camera` models the Orbbec Gemini 335 on the 35-deg head mount (16:9 sensor: 86x55 deg FOV).
    Pass `head_width=640, head_height=360` (or `1280, 720`) for full 16:9 86x55 deg FOV; defaults to
    `width, height` for backwards compatibility with uniform-grid callers.
    """
    base = f"{robot_prim_prefix}/Geometry/pelvis/waist_yaw_link/waist_roll_link/torso_link"
    l_wrist = (
        f"{base}/left_shoulder_pitch_link/left_shoulder_roll_link/left_shoulder_yaw_link/"
        "left_elbow_link/left_wrist_roll_link/left_wrist_pitch_link/left_wrist_yaw_link"
    )
    r_wrist = (
        f"{base}/right_shoulder_pitch_link/right_shoulder_roll_link/right_shoulder_yaw_link/"
        "right_elbow_link/right_wrist_roll_link/right_wrist_pitch_link/right_wrist_yaw_link"
    )
    return {
        "head_camera": CameraCfg(
            prim_path=f"{base}/head_camera",
            spawn=None,
            width=head_width if head_width is not None else width,
            height=head_height if head_height is not None else height,
            data_types=["rgb"],
        ),
        "left_wrist_camera": CameraCfg(
            prim_path=f"{l_wrist}/left_wrist_camera",
            spawn=None,
            width=width,
            height=height,
            data_types=["rgb"],
        ),
        "right_wrist_camera": CameraCfg(
            prim_path=f"{r_wrist}/right_wrist_camera",
            spawn=None,
            width=width,
            height=height,
            data_types=["rgb"],
        ),
    }


def make_tactile_sensor_cfg(robot_prim_prefix: str = "{ENV_REGEX_NS}/Robot") -> ContactSensorCfg:
    """Create a 10-fingertip ContactSensorCfg matching all 10 Revo2 *_touch_link bodies."""
    return ContactSensorCfg(
        prim_path=f"{robot_prim_prefix}/.*/.*_touch_link",
        update_period=0.0,
        history_length=1,
        track_air_time=False,
    )
