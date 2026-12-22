"""Adaptive Closed-Loop Whole-Body Cylindrical-Grasp Expert + 9-DoF Stratified LHS Sampler
for `humanoid_scene/home` Small-Bottle-to-Large-Tray Loco-Manipulation on Unitree G1 EDU U8 + BrainCo Revo2.

Physically grounded from live USD Revo2 kinematic calibration (`right_middle_proximal_link` frame):
  1. Small Ergonomic Bottle (`small_bottle.usda`): diameter 4.4 cm (r=0.022 m), height 12.6 cm,
     mass 0.16 kg, low COM (z=0.044 m), friction=1.60 ("max"). Fits squarely inside Revo2's 4-finger
     + opposed-thumb cylindrical wrap with 7.2 cm entry aperture when open.
  2. Large Storage Tray (`large_tray.usda`): 28 cm x 34 cm rectangular organizer tray with 2.4 cm
     retaining walls (inner basin 25.6 x 31.6 cm -> 3.8x area of old plate).
  3. 4-Phase Thumb-Abduction (`thumb_lat`) + Thumb-Flexion (`thumb_oc`) + 4-Finger Choreography:
       - Phase A (Pre-Shape & Approach): `thumb_lat=0.88`, `thumb_oc=0.00`, `fingers=0.00` creates a
         7.2 cm wide funnel (4 fingers at Y=+1.6 cm, open thumb at Y=+8.8 cm). Approach glides forward
         at +2.0 cm lateral clearance (`-u_palm`) so fingers never bump the bottle, then slides gently
         inward (`+u_palm`) to seat the bottle at exact wrap center `(X=+1.0 cm, Y=+2.8 cm)`.
       - Phase B (Early Close `s in [0.0, 0.50]`): 4 fingers wrap first (`0.00 -> 0.70`) to pull bottle
         snugly against palm while `thumb_lat` holds opposition (`0.88 -> 0.85`) and `thumb_oc` starts
         gently (`0.00 -> 0.35`) without tipping the cylinder.
       - Phase C (Power Lock `s in [0.50, 1.00]`): 4 fingers complete wrap (`0.70 -> 0.92`) while
         `thumb_lat` centers (`0.85 -> 0.78`, level with index/middle & bottle COM) and `thumb_oc`
         locks radially (`0.35 -> 0.92`) against the palm -> zero-torque 360-deg form closure!
       - Phase D (Thumb-First Release & Pure Backward Slide-Out): in the large tray, `thumb_oc` releases
         first (`0.92 -> 0.00`, `thumb_lat -> 0.90`), then 4 fingers smoothly unwrap (`0.92 -> 0.00`),
         followed by pure `-u_finger` backward retreat leaving the bottle standing calmly in the tray.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as ScipyRotation

from isaac_sim4OpenHLM.config.g1_edu_u8_revo2_cfg import (
    BODY_JOINT_NAMES_29,
    SONIC_DEFAULT_ANGLES_29,
)
from isaac_sim4OpenHLM.controllers.sonic_wbc import LocomotionMode, quat_yaw

# MuJoCo/hardware indices of the 10 controlled upper-body joints: waist[12:15] + right_arm[22:29]
CTRL_HW_IDX_10 = np.array([12, 13, 14, 22, 23, 24, 25, 26, 27, 28], dtype=np.int64)

# Exact geometry of `small_bottle.usda` (bottom at local z=0.000, height=0.126m, r=0.022m)
# and `large_tray.usda` (bottom at local z=0.000, outer 0.28x0.34m, inner 0.256x0.316m, floor z=0.010m).
TABLE_TOP_Z = 0.740
BOTTLE_CENTER_LOCAL_Z = 0.062
BOTTLE_GRASP_LOCAL_Z = 0.056
PLATE_OUTER_RADIUS_M = 0.170  # half-width of large tray (for legacy plotting)
PLATE_ACCEPT_RADIUS_M = 0.145  # legacy scalar summary
TRAY_INNER_HALF_X = 0.116  # 23.2 cm inner X span (actual inner cavity 25.6 cm)
TRAY_INNER_HALF_Y = 0.146  # 29.2 cm inner Y span (actual inner cavity 31.6 cm)

# Canonical Revo2 Stark 6-channel hand presets: [thumb_oc, thumb_lat, index, middle, ring, little]
HAND_RELAXED_6 = np.array([0.00, 0.35, 0.00, 0.00, 0.00, 0.00], dtype=np.float64)
HAND_OPEN_OPPOSE_6 = np.array([0.00, 0.88, 0.00, 0.00, 0.00, 0.00], dtype=np.float64)
HAND_CLOSE_MID_6 = np.array([0.35, 0.85, 0.70, 0.70, 0.70, 0.70], dtype=np.float64)
HAND_GRASP_FIRM_6 = np.array([0.92, 0.78, 0.92, 0.92, 0.92, 0.92], dtype=np.float64)
HAND_RELEASE_THUMB_6 = np.array([0.00, 0.90, 0.75, 0.75, 0.75, 0.75], dtype=np.float64)
HAND_RELEASE_OPEN_6 = np.array([0.00, 0.90, 0.00, 0.00, 0.00, 0.00], dtype=np.float64)


def _to_torch(x):
    return x.torch if hasattr(x, "torch") else x


def min_jerk(s: float) -> float:
    """Fifth-order minimum-jerk scalar blend in [0, 1]."""
    u = float(np.clip(s, 0.0, 1.0))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def min_jerk_vel_norm(s: float) -> float:
    """Derivative of min_jerk w.r.t. normalized time s in [0, 1]."""
    u = float(np.clip(s, 0.0, 1.0))
    return 30.0 * u * u * (1.0 - u) * (1.0 - u)


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )


def _clip_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > max_norm and n > 1e-12:
        return v * (max_norm / n)
    return v


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def compute_bottle_point_world(
    bottle_pos: np.ndarray, bottle_quat_xyzw: np.ndarray, local_z: float = BOTTLE_CENTER_LOCAL_Z
) -> np.ndarray:
    """Map a point along the bottle's local +Z axis into world coordinates."""
    R_b = ScipyRotation.from_quat(bottle_quat_xyzw).as_matrix()
    return np.asarray(bottle_pos, dtype=np.float64) + R_b @ np.array([0.0, 0.0, local_z], dtype=np.float64)


def evaluate_episode_quality_gate(
    final_raw_state: dict[str, Any],
    *,
    any_tick_fallen: bool,
    table_top_z: float = TABLE_TOP_Z,
    plate_accept_radius_m: float = PLATE_ACCEPT_RADIUS_M,
) -> dict[str, Any]:
    """Minimal 2-condition Quality Gate:
    (1) Robot never falls and finishes upright (`not_fallen`);
    (2) Bottle geometric 3D center rests cleanly inside the large storage tray basin (`bottle_in_plate`).
    """
    up_z = float(final_raw_state["up_z"])
    pelvis_z = float(final_raw_state["root_pos"][2])
    not_fallen = (not bool(any_tick_fallen)) and (up_z >= 0.80) and (pelvis_z >= 0.55)

    p_center = compute_bottle_point_world(
        final_raw_state["bottle_pos"], final_raw_state["bottle_quat_xyzw"], BOTTLE_CENTER_LOCAL_Z
    )
    plate_pos = np.asarray(final_raw_state["plate_pos"], dtype=np.float64)
    plate_quat = np.asarray(final_raw_state["plate_quat_xyzw"], dtype=np.float64)
    bottle_vel = np.asarray(final_raw_state["bottle_lin_vel_w"], dtype=np.float64)

    # Evaluate inside oriented rectangular tray frame (handles randomized tray yaw cleanly)
    R_tray = ScipyRotation.from_quat(plate_quat).as_matrix()
    d_local = R_tray.T @ (p_center - plate_pos)
    dx_local = abs(float(d_local[0]))
    dy_local = abs(float(d_local[1]))
    d_center_plate_xy = float(np.linalg.norm(p_center[:2] - plate_pos[:2]))
    center_z = float(p_center[2])
    bottle_speed = float(np.linalg.norm(bottle_vel))

    in_tray_xy = (dx_local <= TRAY_INNER_HALF_X) and (dy_local <= TRAY_INNER_HALF_Y)
    z_on_tray = (table_top_z + 0.015) <= center_z <= (table_top_z + 0.160)
    settled = bottle_speed <= 0.12
    bottle_in_plate = in_tray_xy and z_on_tray and settled

    R_b = ScipyRotation.from_quat(final_raw_state["bottle_quat_xyzw"]).as_matrix()
    bottle_up_z = float(R_b[2, 2])

    return {
        "passed": bool(not_fallen and bottle_in_plate),
        "not_fallen": bool(not_fallen),
        "bottle_in_plate": bool(bottle_in_plate),
        "final_up_z": round(up_z, 4),
        "final_pelvis_z": round(pelvis_z, 4),
        "bottle_center_world": [round(float(x), 4) for x in p_center],
        "plate_pos_world": [round(float(x), 4) for x in plate_pos],
        "tray_local_abs_xy_m": [round(dx_local, 4), round(dy_local, 4)],
        "final_center_to_plate_xy_m": round(d_center_plate_xy, 4),
        "final_bottle_speed_m_s": round(bottle_speed, 4),
        "bottle_upright_cos": round(bottle_up_z, 4),
    }


@dataclass
class EpisodeResetSample:
    episode_slot: int
    robot_xy_yaw: tuple[float, float, float]
    bottle_xy_yaw: tuple[float, float, float]
    plate_xy_yaw: tuple[float, float, float]
    walk_speed: float = 0.28
    tempo_scale: float = 1.0
    label: str = "lhs"

    def to_reset_overrides(self) -> dict[str, Any]:
        return {
            "robot_xy_yaw": self.robot_xy_yaw,
            "bottle_xy_yaw": self.bottle_xy_yaw,
            "plate_xy_yaw": self.plate_xy_yaw,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StratifiedHomeResetSampler:
    """9-DoF Stratified Latin Hypercube Sampler for maximum initial distribution coverage
    in `humanoid_scene/home` (Robot XY+yaw, Small Bottle XY+yaw, Large Tray XY+yaw + walk speed/tempo).
    """

    # Wide physically feasible bounds for oak tabletop (x in [0.43, 1.13], y in [-0.576, 0.576])
    # and 28x34cm Large Storage Tray (zero table-edge overhang & zero bottle-tray overlap).
    ROBOT_X_RANGE = (-0.12, 0.02)
    ROBOT_Y_RANGE = (-0.16, 0.16)
    ROBOT_YAW_DEG_RANGE = (-15.0, 15.0)

    BOTTLE_X_RANGE = (0.53, 0.68)
    BOTTLE_Y_RANGE = (-0.34, -0.07)

    PLATE_X_RANGE = (0.59, 0.72)
    PLATE_Y_RANGE = (0.09, 0.30)
    TRAY_YAW_DEG_RANGE = (-16.0, 16.0)

    WALK_SPEED_RANGE = (0.24, 0.34)
    TEMPO_SCALE_RANGE = (0.90, 1.12)

    MIN_PLATE_LEFT_OF_BOTTLE_M = 0.25
    MIN_BOTTLE_PLATE_DIST_M = 0.26
    MAX_BOTTLE_PLATE_DIST_M = 0.58

    def __init__(self, num_episodes: int = 100, seed: int = 2026):
        self.num_episodes = int(num_episodes)
        self.rng = np.random.default_rng(seed)
        self._base_samples = self._build_lhs_plan()

    @staticmethod
    def canonical_sample(slot: int = 0) -> EpisodeResetSample:
        return EpisodeResetSample(
            episode_slot=slot,
            robot_xy_yaw=(0.0, 0.0, 0.0),
            bottle_xy_yaw=(0.60, -0.18, 0.0),
            plate_xy_yaw=(0.62, 0.16, 0.0),
            walk_speed=0.28,
            tempo_scale=1.0,
            label="canonical",
        )

    @classmethod
    def corner_stress_samples(cls) -> list[EpisodeResetSample]:
        """7 deterministic stress-test scenarios covering center + wide distribution boundaries."""
        return [
            cls.canonical_sample(0),
            EpisodeResetSample(
                1, (-0.11, -0.14, math.radians(14.0)), (0.67, -0.30, 1.2), (0.65, 0.16, math.radians(-10.0)),
                walk_speed=0.30, tempo_scale=1.0, label="far_back_right_pos_yaw",
            ),
            EpisodeResetSample(
                2, (-0.08, 0.14, math.radians(-14.0)), (0.55, -0.10, -2.1), (0.69, 0.25, math.radians(12.0)),
                walk_speed=0.28, tempo_scale=0.95, label="left_neg_yaw_tray_deep",
            ),
            EpisodeResetSample(
                3, (0.01, -0.12, math.radians(-10.0)), (0.67, -0.26, 0.5), (0.60, 0.12, math.radians(-12.0)),
                walk_speed=0.26, tempo_scale=1.05, label="bottle_deep_tray_near",
            ),
            EpisodeResetSample(
                4, (-0.10, 0.06, math.radians(12.0)), (0.54, -0.32, -0.9), (0.67, 0.11, math.radians(8.0)),
                walk_speed=0.32, tempo_scale=0.92, label="far_right_bottle_center_tray",
            ),
            EpisodeResetSample(
                5, (-0.05, 0.12, math.radians(8.0)), (0.61, -0.08, 2.8), (0.61, 0.28, math.radians(-14.0)),
                walk_speed=0.27, tempo_scale=1.08, label="center_bottle_far_left_tray",
            ),
            EpisodeResetSample(
                6, (0.00, 0.04, math.radians(-12.0)), (0.65, -0.18, -1.5), (0.71, 0.22, math.radians(6.0)),
                walk_speed=0.29, tempo_scale=1.0, label="both_deep_wide_span",
            ),
        ]

    def _is_feasible(self, bx: float, by: float, px: float, py: float) -> bool:
        if (py - by) < self.MIN_PLATE_LEFT_OF_BOTTLE_M:
            return False
        d = math.hypot(px - bx, py - by)
        if not (self.MIN_BOTTLE_PLATE_DIST_M <= d <= self.MAX_BOTTLE_PLATE_DIST_M):
            return False
        return True

    def _lerp(self, u: float, bounds: tuple[float, float]) -> float:
        return float(bounds[0] + u * (bounds[1] - bounds[0]))

    def _build_lhs_plan(self) -> list[EpisodeResetSample]:
        samples: list[EpisodeResetSample] = [self.canonical_sample(0)]
        n_lhs = max(0, self.num_episodes - 1)
        if n_lhs == 0:
            return samples

        dims = 11
        strata = np.empty((n_lhs, dims), dtype=np.float64)
        for d in range(dims):
            perm = self.rng.permutation(n_lhs)
            strata[:, d] = (perm + self.rng.uniform(0.05, 0.95, size=n_lhs)) / float(n_lhs)

        for i in range(n_lhs):
            rx = self._lerp(strata[i, 0], self.ROBOT_X_RANGE)
            ry = self._lerp(strata[i, 1], self.ROBOT_Y_RANGE)
            ryaw = math.radians(self._lerp(strata[i, 2], self.ROBOT_YAW_DEG_RANGE))
            byaw = float(self._lerp(strata[i, 5], (-math.pi, math.pi)))
            pyaw = math.radians(self._lerp(strata[i, 8], self.TRAY_YAW_DEG_RANGE))
            ws = self._lerp(strata[i, 9], self.WALK_SPEED_RANGE)
            ts = self._lerp(strata[i, 10], self.TEMPO_SCALE_RANGE)

            bx = self._lerp(strata[i, 3], self.BOTTLE_X_RANGE)
            by = self._lerp(strata[i, 4], self.BOTTLE_Y_RANGE)
            px = self._lerp(strata[i, 6], self.PLATE_X_RANGE)
            py = self._lerp(strata[i, 7], self.PLATE_Y_RANGE)

            for _ in range(200):
                if self._is_feasible(bx, by, px, py):
                    break
                bx = float(self.rng.uniform(*self.BOTTLE_X_RANGE))
                by = float(self.rng.uniform(*self.BOTTLE_Y_RANGE))
                px = float(self.rng.uniform(*self.PLATE_X_RANGE))
                py = float(self.rng.uniform(*self.PLATE_Y_RANGE))

            if not self._is_feasible(bx, by, px, py):
                by = float(np.clip(by, -0.32, -0.10))
                py = float(np.clip(by + 0.30, 0.12, 0.28))

            samples.append(
                EpisodeResetSample(
                    episode_slot=i + 1,
                    robot_xy_yaw=(round(rx, 4), round(ry, 4), round(ryaw, 4)),
                    bottle_xy_yaw=(round(bx, 4), round(by, 4), round(byaw, 4)),
                    plate_xy_yaw=(round(px, 4), round(py, 4), round(pyaw, 4)),
                    walk_speed=round(ws, 4),
                    tempo_scale=round(ts, 4),
                    label=f"lhs_{i + 1:03d}",
                )
            )
        return samples

    def get_slot_sample(self, slot: int, retry_idx: int = 0) -> EpisodeResetSample:
        base = self._base_samples[slot % len(self._base_samples)]
        if retry_idx == 0:
            return base
        for _ in range(100):
            rx = float(np.clip(base.robot_xy_yaw[0] + self.rng.uniform(-0.025, 0.025), *self.ROBOT_X_RANGE))
            ry = float(np.clip(base.robot_xy_yaw[1] + self.rng.uniform(-0.03, 0.03), *self.ROBOT_Y_RANGE))
            ryaw = float(
                np.clip(
                    base.robot_xy_yaw[2] + math.radians(self.rng.uniform(-3.0, 3.0)),
                    math.radians(self.ROBOT_YAW_DEG_RANGE[0]),
                    math.radians(self.ROBOT_YAW_DEG_RANGE[1]),
                )
            )
            bx = float(np.clip(base.bottle_xy_yaw[0] + self.rng.uniform(-0.02, 0.02), *self.BOTTLE_X_RANGE))
            by = float(np.clip(base.bottle_xy_yaw[1] + self.rng.uniform(-0.025, 0.025), *self.BOTTLE_Y_RANGE))
            px = float(np.clip(base.plate_xy_yaw[0] + self.rng.uniform(-0.02, 0.02), *self.PLATE_X_RANGE))
            py = float(np.clip(base.plate_xy_yaw[1] + self.rng.uniform(-0.025, 0.025), *self.PLATE_Y_RANGE))
            if self._is_feasible(bx, by, px, py):
                return EpisodeResetSample(
                    episode_slot=base.episode_slot,
                    robot_xy_yaw=(round(rx, 4), round(ry, 4), round(ryaw, 4)),
                    bottle_xy_yaw=(round(bx, 4), round(by, 4), round(base.bottle_xy_yaw[2], 4)),
                    plate_xy_yaw=(round(px, 4), round(py, 4), round(base.plate_xy_yaw[2], 4)),
                    walk_speed=base.walk_speed,
                    tempo_scale=base.tempo_scale,
                    label=f"{base.label}_r{retry_idx}",
                )
        return base


class BottleToPlateExpert:
    """Adaptive whole-body closed-loop cylindrical power-grasp expert for Small Bottle -> Large Tray."""

    def __init__(self, env: Any):
        self.env = env
        self.dt = float(env.control_dt)

        body_names = list(env.robot.body_names)
        self.b_idx = {n: i for i, n in enumerate(body_names)}
        self.num_bodies = len(body_names)
        self.r_base_bidx = self.b_idx["right_base_link"]
        if "right_shoulder_pitch_link" in self.b_idx:
            self.r_sh_bidx = self.b_idx["right_shoulder_pitch_link"]
        else:
            cand = [n for n in body_names if "right_shoulder" in n]
            self.r_sh_bidx = self.b_idx[cand[0]] if cand else self.b_idx["torso_link"]

        self.ctrl_sim_idx_10 = np.array(
            [env.j_idx[BODY_JOINT_NAMES_29[i]] for i in CTRL_HW_IDX_10], dtype=np.int64
        )

        lim_prop = getattr(env.robot.data, "soft_joint_pos_limits", None)
        if lim_prop is None:
            lim_prop = env.robot.data.joint_pos_limits
        limits = _to_torch(lim_prop)[0].detach().cpu().numpy().astype(np.float64)
        self.q_lower_10 = limits[self.ctrl_sim_idx_10, 0].copy()
        self.q_upper_10 = limits[self.ctrl_sim_idx_10, 1].copy()
        # Safe waist bounds for SONIC balance
        self.q_lower_10[0], self.q_upper_10[0] = max(self.q_lower_10[0], -0.80), min(self.q_upper_10[0], 0.80)
        self.q_lower_10[1], self.q_upper_10[1] = max(self.q_lower_10[1], -0.10), min(self.q_upper_10[1], 0.10)
        self.q_lower_10[2], self.q_upper_10[2] = max(self.q_lower_10[2], -0.10), min(self.q_upper_10[2], 0.36)

        # WDLS inverse weights: emphasize 7-DoF right arm + modest waist yaw/pitch
        self.w_inv_10 = np.array(
            [0.26, 0.02, 0.42, 1.00, 1.00, 0.95, 1.15, 1.10, 0.75, 0.70],
            dtype=np.float64,
        )
        # Comfortable upright-palm manipulation nullspace posture
        self.q_nom_10 = np.array(
            [0.0, 0.0, 0.12, -0.30, -0.22, 0.05, 0.85, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )

        self._calibrated = False
        self.R_base_to_palm = np.eye(3, dtype=np.float64)
        self.p_pocket_local = np.array([0.028, 0.005, 0.098], dtype=np.float64)

        self.stage = "WALK_UP"
        self.stage_t = 0.0
        self.episode_t = 0.0
        self.aborted_early = False
        self.abort_reason = ""
        self.walk_speed = 0.28
        self.tempo_scale = 1.0
        self.wbc_init_yaw = 0.0
        self.anchor_xy = np.array([0.18, 0.0], dtype=np.float64)
        self.last_walk_mdir_p: np.ndarray | None = None

        self.q_ref_10 = SONIC_DEFAULT_ANGLES_29[CTRL_HW_IDX_10].copy()
        self.left_arm_ref_7 = SONIC_DEFAULT_ANGLES_29[15:22].copy()
        self.lh_cmd_6 = np.zeros(6, dtype=np.float64)
        self.rh_cmd_6 = HAND_RELAXED_6.copy()
        self.rh_stage_start_6 = HAND_RELAXED_6.copy()
        self.tactile_hold_s = 0.0

        self.seg_p0 = np.zeros(3, dtype=np.float64)
        self.seg_psi0 = 0.0
        self.seg_dur = 1.0
        self.align_p_via = np.zeros(3, dtype=np.float64)
        self.align_p_final = np.zeros(3, dtype=np.float64)
        self.align_psi = 0.0
        self.hold_p = np.zeros(3, dtype=np.float64)
        self.hold_psi = 0.0
        self.p_grasp_local = self.p_pocket_local.copy()

    def _calibrate_palm_from_live_links(self) -> None:
        """Self-calibrate canonical palm frame [u_finger, u_palm_in, u_up] and exact cylindrical wrap
        center `(X=+1.0 cm, Y=+2.8 cm)` measured from Revo2's USD finger kinematics.
        """
        body_pos = _to_torch(self.env.robot.data.body_link_pos_w)[0].detach().cpu().numpy().astype(np.float64)
        body_quat = _to_torch(self.env.robot.data.body_link_quat_w)[0].detach().cpu().numpy().astype(np.float64)

        p_base = body_pos[self.r_base_bidx]
        R_base = ScipyRotation.from_quat(body_quat[self.r_base_bidx]).as_matrix()

        p_mid_prox = body_pos[self.b_idx["right_middle_proximal_link"]]
        p_mid_dist = body_pos[self.b_idx["right_middle_distal_link"]]
        p_idx_prox = body_pos[self.b_idx["right_index_proximal_link"]]
        p_pky_prox = body_pos[self.b_idx["right_pinky_proximal_link"]]

        u_finger = p_mid_dist - p_mid_prox
        u_finger = u_finger / max(float(np.linalg.norm(u_finger)), 1e-6)
        u_up = p_idx_prox - p_pky_prox
        u_up = u_up - np.dot(u_up, u_finger) * u_finger
        u_up = u_up / max(float(np.linalg.norm(u_up)), 1e-6)
        u_palm = np.cross(u_up, u_finger)
        u_palm = u_palm / max(float(np.linalg.norm(u_palm)), 1e-6)
        u_finger = np.cross(u_palm, u_up)

        R_palm_w = np.column_stack([u_finger, u_palm, u_up])
        self.R_base_to_palm = R_base.T @ R_palm_w

        # Exact cylindrical wrap center from Revo2 kinematic probe:
        #   X = +0.010 m ahead of middle_proximal knuckle
        #   Y = +0.028 m inward from palm surface (exact center of r=2.2cm bottle inside closed 4-finger + thumb ring!)
        #   Z = middle knuckle height (centered between index & pinky, right at bottle COM/grasp waist)
        p_pocket_w = p_mid_prox + 0.010 * u_finger + 0.028 * u_palm
        self.p_pocket_local = R_base.T @ (p_pocket_w - p_base)
        self.p_grasp_local = self.p_pocket_local.copy()
        self._calibrated = True
        print(
            f"[BottleExpert] Self-calibrated cylindrical wrap pocket: "
            f"p_pocket_local={np.round(self.p_pocket_local, 4).tolist()}",
            flush=True,
        )

    def _get_live_palm_pose_and_shoulder(
        self, use_locked_grasp_pt: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        body_pos = _to_torch(self.env.robot.data.body_link_pos_w)[0].detach().cpu().numpy().astype(np.float64)
        body_quat = _to_torch(self.env.robot.data.body_link_quat_w)[0].detach().cpu().numpy().astype(np.float64)
        p_base_w = body_pos[self.r_base_bidx]
        R_base_w = ScipyRotation.from_quat(body_quat[self.r_base_bidx]).as_matrix()
        loc = self.p_grasp_local if use_locked_grasp_pt else self.p_pocket_local
        p_ee_w = p_base_w + R_base_w @ loc
        R_palm_w = R_base_w @ self.R_base_to_palm
        p_sh_w = body_pos[self.r_sh_bidx]
        return p_base_w, p_ee_w, R_palm_w, p_sh_w

    def _compute_approach_yaw(self, target_xy: np.ndarray, p_sh_w: np.ndarray) -> float:
        dx = float(target_xy[0] - p_sh_w[0])
        dy = float(target_xy[1] - p_sh_w[1])
        return float(np.clip(math.atan2(dy, max(dx, 0.14)), -0.48, 0.48))

    @staticmethod
    def _palm_rot_from_yaw(psi: float) -> np.ndarray:
        """Canonical upright cylindrical grasp palm: X=fingers=[cos,sin,0], Y=palm_in=[-sin,cos,0], Z=thumb_up=[0,0,1]."""
        c, s = math.cos(psi), math.sin(psi)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _world_vec_to_planner(self, v_world_xy: np.ndarray) -> np.ndarray:
        c = math.cos(-self.wbc_init_yaw)
        s = math.sin(-self.wbc_init_yaw)
        return np.array(
            [c * float(v_world_xy[0]) - s * float(v_world_xy[1]), s * float(v_world_xy[0]) + c * float(v_world_xy[1]), 0.0],
            dtype=np.float64,
        )

    def reset(self, sample: EpisodeResetSample, raw_state: dict[str, Any]) -> None:
        if not self._calibrated:
            self._calibrate_palm_from_live_links()

        self.walk_speed = float(sample.walk_speed)
        self.tempo_scale = float(sample.tempo_scale)
        self.wbc_init_yaw = float(getattr(self.env, "_wbc_init_yaw", raw_state["yaw"]))

        r0 = raw_state["root_pos"]
        b0 = raw_state["bottle_pos"]
        p0 = raw_state["plate_pos"]

        # Always perform an explicit >= 0.15 m forward step & center right shoulder nicely between bottle and tray
        x_min_step = float(r0[0]) + 0.150
        x_ideal = max(float(b0[0]), float(p0[0])) - 0.40
        x_anchor = float(np.clip(max(x_ideal, x_min_step), 0.16, 0.24))
        y_anchor = float(np.clip(0.65 * float(b0[1]) + 0.35 * float(p0[1]) + 0.11, -0.16, 0.15))
        self.anchor_xy = np.array([x_anchor, y_anchor], dtype=np.float64)

        self.stage = "WALK_UP"
        self.stage_t = 0.0
        self.episode_t = 0.0
        self.aborted_early = False
        self.abort_reason = ""
        self.last_walk_mdir_p = None

        self.q_ref_10 = raw_state["body_q_hw"][CTRL_HW_IDX_10].copy()
        self.left_arm_ref_7 = SONIC_DEFAULT_ANGLES_29[15:22].copy()
        self.lh_cmd_6 = np.zeros(6, dtype=np.float64)
        self.rh_cmd_6 = HAND_RELAXED_6.copy()
        self.rh_stage_start_6 = HAND_RELAXED_6.copy()
        self.tactile_hold_s = 0.0
        self.p_grasp_local = self.p_pocket_local.copy()

        self.env.wbc.set_upper_body_target(None)

    def _enter_stage(self, new_stage: str, raw_state: dict[str, Any], dur_base_s: float) -> None:
        use_locked = new_stage in ("LIFT", "TRANSPORT_PLATE", "LOWER_TO_PLATE", "RELEASE", "RETREAT", "FINAL_SETTLE")
        p_base_w, p_ee_w, R_palm_w, p_sh_w = self._get_live_palm_pose_and_shoulder(use_locked_grasp_pt=use_locked)
        self.stage = new_stage
        self.stage_t = 0.0
        self.seg_p0 = p_ee_w.copy()
        self.seg_psi0 = float(math.atan2(R_palm_w[1, 0], R_palm_w[0, 0]))
        self.seg_dur = max(0.15, float(dur_base_s) * self.tempo_scale)
        self.rh_stage_start_6 = self.rh_cmd_6.copy()

        if new_stage == "ALIGN_POCKET":
            # Compute collision-free L-shaped glide:
            # 1) Glide forward along +u_finger with -0.020*u_palm (right side clearance -> fingers never bump bottle!)
            # 2) Slide gently inward +0.020*u_palm to seat cylinder cleanly in palm wrap center!
            pbw = compute_bottle_point_world(
                raw_state["bottle_pos"], raw_state["bottle_quat_xyzw"], BOTTLE_GRASP_LOCAL_Z
            )
            # Compensate slight SONIC upward Z-offset (-0.008 m) while keeping pinky clear of tabletop
            pbw[2] = max(float(pbw[2]) - 0.006, TABLE_TOP_Z + 0.048)
            psi_a = self._compute_approach_yaw(pbw[:2], p_sh_w)
            R_a = self._palm_rot_from_yaw(psi_a)
            u_palm_a = R_a[:, 1]
            self.align_p_via = pbw - 0.022 * u_palm_a
            self.align_p_final = pbw.copy()
            self.align_psi = psi_a

        elif new_stage == "CLOSE_GRASP":
            # Lock current rigid pocket pose (zero arm motion while thumb + 4 fingers wrap smoothly!)
            self.hold_p = p_ee_w.copy()
            self.hold_psi = float(math.atan2(R_palm_w[1, 0], R_palm_w[0, 0]))
            self.tactile_hold_s = 0.0

        elif new_stage == "LIFT":
            # Lock the ACTUAL grasped bottle center rigidly in right_base_link so LOWER_TO_PLATE places
            # the bottle's true center directly over the large storage tray!
            body_quat = _to_torch(self.env.robot.data.body_link_quat_w)[0].detach().cpu().numpy().astype(np.float64)
            R_base_w = ScipyRotation.from_quat(body_quat[self.r_base_bidx]).as_matrix()
            p_bot_now = compute_bottle_point_world(
                raw_state["bottle_pos"], raw_state["bottle_quat_xyzw"], BOTTLE_GRASP_LOCAL_Z
            )
            self.p_grasp_local = R_base_w.T @ (p_bot_now - p_base_w)
            self.seg_p0 = p_bot_now.copy()

    def _solve_closed_loop_wdls_ik(
        self,
        p_des: np.ndarray,
        v_ff: np.ndarray,
        R_palm_des: np.ndarray,
        raw_state: dict[str, Any],
        *,
        use_locked_grasp_pt: bool = False,
        kp_pos: float = 5.0,
        kp_rot: float = 3.5,
        damping: float = 0.070,
        dq_max: float = 1.8,
    ) -> np.ndarray:
        p_base_w, p_ee_w, R_palm_w, _ = self._get_live_palm_pose_and_shoulder(use_locked_grasp_pt=use_locked_grasp_pt)
        r_lever_w = p_ee_w - p_base_w

        J_all = _to_torch(self.env.robot.data.body_link_jacobian_w)[0].detach().cpu().numpy().astype(np.float64)
        col_off = int(J_all.shape[2] - len(self.env.joint_names))
        jac_bidx = self.r_base_bidx - 1 if (J_all.shape[0] == self.num_bodies - 1) else self.r_base_bidx
        cols = col_off + self.ctrl_sim_idx_10
        J_base = J_all[jac_bidx, :, cols]
        if J_base.shape == (10, 6):
            J_base = J_base.T

        J_v = J_base[0:3, :] - _skew(r_lever_w) @ J_base[3:6, :]
        J_w = J_base[3:6, :]
        J = np.vstack([J_v, J_w])

        e_pos = _clip_norm(p_des - p_ee_w, 0.14)
        e_rot = _clip_norm(ScipyRotation.from_matrix(R_palm_des @ R_palm_w.T).as_rotvec(), 0.70)

        twist = np.concatenate([v_ff + kp_pos * e_pos, kp_rot * e_rot], axis=0)
        JW = J * self.w_inv_10[None, :]
        A = JW @ J.T + (damping * damping) * np.eye(6, dtype=np.float64)
        J_pinv = JW.T @ np.linalg.solve(A, np.eye(6, dtype=np.float64))

        q_actual_10 = raw_state["body_q_hw"][CTRL_HW_IDX_10]
        N = np.eye(10, dtype=np.float64) - J_pinv @ J
        dq = np.clip(J_pinv @ twist + 0.42 * (N @ (self.q_nom_10 - q_actual_10)), -dq_max, dq_max)

        q_next = self.q_ref_10 + self.dt * dq
        lead_bound = np.array([0.36, 0.12, 0.34, 0.60, 0.56, 0.56, 0.60, 0.56, 0.44, 0.44], dtype=np.float64)
        q_next = np.clip(q_next, q_actual_10 - lead_bound, q_actual_10 + lead_bound)
        q_next = np.clip(q_next, self.q_lower_10, self.q_upper_10)
        self.q_ref_10 = q_next
        return q_next

    def _apply_upper_body_override(self, q_ref_10: np.ndarray, prev_q_ref_10: np.ndarray) -> None:
        upper_q_17 = np.empty(17, dtype=np.float64)
        upper_q_17[0:3] = q_ref_10[0:3]
        upper_q_17[3:10] = self.left_arm_ref_7
        upper_q_17[10:17] = q_ref_10[3:10]

        upper_dq_17 = np.zeros(17, dtype=np.float64)
        upper_dq_17[0:3] = np.clip((q_ref_10[0:3] - prev_q_ref_10[0:3]) / self.dt, -2.0, 2.0)
        upper_dq_17[10:17] = np.clip((q_ref_10[3:10] - prev_q_ref_10[3:10]) / self.dt, -2.5, 2.5)

        # Pure SONIC tracking (direct_arm_override=False) -> 100% compatible with 30 Hz step_vla_chunk replay!
        self.env.wbc.set_upper_body_target(upper_q_17, upper_dq_17, direct_arm_override=False)

    def step(self, raw_state: dict[str, Any]) -> tuple[np.ndarray, bool]:
        self.stage_t += self.dt
        self.episode_t += self.dt

        if self.episode_t > 24.0:
            self.aborted_early = True
            self.abort_reason = f"timeout_in_{self.stage}"
            self.stage = "DONE"
            return np.concatenate([self.lh_cmd_6, self.rh_cmd_6]), True

        if raw_state["up_z"] < 0.55 or raw_state["root_pos"][2] < 0.45:
            self.aborted_early = True
            self.abort_reason = f"fallen_in_{self.stage}"
            self.stage = "DONE"
            return np.concatenate([self.lh_cmd_6, self.rh_cmd_6]), True

        f_planner_table = self._world_vec_to_planner(np.array([1.0, 0.0], dtype=np.float64))
        p_pelvis = raw_state["root_pos"]
        yaw_pelvis = float(raw_state["yaw"])
        v_pelvis_xy = float(np.linalg.norm(raw_state["root_lin_vel_w"][:2]))
        wz_pelvis = abs(float(raw_state["root_ang_vel_b"][2]))

        # ---- STAGE 1: WALK_UP ----
        if self.stage == "WALK_UP":
            delta_w = self.anchor_xy - p_pelvis[:2]
            dist = float(np.linalg.norm(delta_w))
            yaw_err = abs(_wrap_angle(yaw_pelvis))

            arrived = (
                (dist <= 0.048 and yaw_err <= math.radians(6.0))
                or (p_pelvis[0] >= self.anchor_xy[0] - 0.025 and abs(delta_w[1]) <= 0.065 and yaw_err <= math.radians(7.0))
                or (self.stage_t >= 3.2 and p_pelvis[0] >= 0.12)
            )
            if arrived and self.stage_t >= 0.55:
                self.env.wbc.set_locomotion_command(
                    LocomotionMode.IDLE,
                    movement_direction=(0.0, 0.0, 0.0),
                    facing_direction=f_planner_table,
                )
                self.stage = "SETTLE_STAND"
                self.stage_t = 0.0
            else:
                mdir_p = self._world_vec_to_planner(delta_w / max(dist, 1e-6))
                if self.last_walk_mdir_p is None:
                    self.last_walk_mdir_p = mdir_p
                else:
                    dot_m = float(np.clip(np.dot(mdir_p[:2], self.last_walk_mdir_p[:2]), -1.0, 1.0))
                    if math.acos(dot_m) >= math.radians(7.0):
                        self.last_walk_mdir_p = mdir_p
                spd = float(np.clip(self.walk_speed * min(1.0, max(dist / 0.14, 0.72)), 0.21, self.walk_speed))
                self.env.wbc.set_locomotion_command(
                    LocomotionMode.SLOW_WALK,
                    movement_direction=self.last_walk_mdir_p,
                    facing_direction=f_planner_table,
                    speed=spd,
                )
            self.rh_cmd_6 = HAND_RELAXED_6.copy()
            return np.concatenate([self.lh_cmd_6, self.rh_cmd_6]), False

        # ---- STAGE 2: SETTLE_STAND ----
        if self.stage == "SETTLE_STAND":
            self.env.wbc.set_locomotion_command(
                LocomotionMode.IDLE,
                movement_direction=(0.0, 0.0, 0.0),
                facing_direction=f_planner_table,
            )
            self.rh_cmd_6 = HAND_RELAXED_6.copy()
            settled = (self.stage_t >= 0.45 and v_pelvis_xy <= 0.045 and wz_pelvis <= 0.10) or (self.stage_t >= 1.25)
            if settled:
                self.q_ref_10 = raw_state["body_q_hw"][CTRL_HW_IDX_10].copy()
                self.left_arm_ref_7 = raw_state["body_q_hw"][15:22].copy()
                self._enter_stage("HIGH_READY", raw_state, dur_base_s=0.80)
            return np.concatenate([self.lh_cmd_6, self.rh_cmd_6]), False

        self.env.wbc.set_locomotion_command(
            LocomotionMode.IDLE,
            movement_direction=(0.0, 0.0, 0.0),
            facing_direction=f_planner_table,
        )
        self.left_arm_ref_7 = 0.94 * self.left_arm_ref_7 + 0.06 * SONIC_DEFAULT_ANGLES_29[15:22]

        prev_q_ref_10 = self.q_ref_10.copy()
        use_locked = self.stage in ("LIFT", "TRANSPORT_PLATE", "LOWER_TO_PLATE", "RELEASE", "RETREAT", "FINAL_SETTLE")
        _, p_ee_w, R_palm_w, p_sh_w = self._get_live_palm_pose_and_shoulder(use_locked_grasp_pt=use_locked)

        p_bottle_waist = compute_bottle_point_world(
            raw_state["bottle_pos"], raw_state["bottle_quat_xyzw"], BOTTLE_GRASP_LOCAL_Z
        )
        p_bottle_waist[2] = max(float(p_bottle_waist[2]) - 0.006, TABLE_TOP_Z + 0.048)
        p_plate = raw_state["plate_pos"].copy()

        # ---- STAGE 3: HIGH_READY (CLEAR TABLE EDGE & ABDUCT THUMB WIDE TO 0.88) ----
        if self.stage == "HIGH_READY":
            psi_tgt = self._compute_approach_yaw(p_bottle_waist[:2], p_sh_w)
            p_tgt = np.array(
                [
                    min(float(p_bottle_waist[0]) - 0.16, 0.40),
                    float(np.clip(p_bottle_waist[1] - 0.04, p_sh_w[1] - 0.22, p_sh_w[1] + 0.16)),
                    TABLE_TOP_Z + 0.165,
                ],
                dtype=np.float64,
            )
            s = min(self.stage_t / self.seg_dur, 1.0)
            b = min_jerk(s)
            p_des = (1.0 - b) * self.seg_p0 + b * p_tgt
            v_ff = (p_tgt - self.seg_p0) * (min_jerk_vel_norm(s) / self.seg_dur) if s < 1.0 else np.zeros(3)
            psi_des = self.seg_psi0 + b * _wrap_angle(psi_tgt - self.seg_psi0)
            self.rh_cmd_6 = (1.0 - b) * self.rh_stage_start_6 + b * HAND_OPEN_OPPOSE_6

            q_next = self._solve_closed_loop_wdls_ik(p_des, v_ff, self._palm_rot_from_yaw(psi_des), raw_state)
            self._apply_upper_body_override(q_next, prev_q_ref_10)

            if (s >= 1.0 and p_ee_w[2] >= TABLE_TOP_Z + 0.115) or self.stage_t >= self.seg_dur + 0.45:
                self._enter_stage("PRE_GRASP", raw_state, dur_base_s=0.90)

        # ---- STAGE 4: PRE_GRASP (10.5 CM BEHIND & 2.2 CM RIGHT OF BOTTLE -> ZERO-COLLISION FUNNEL!) ----
        elif self.stage == "PRE_GRASP":
            psi_tgt = self._compute_approach_yaw(p_bottle_waist[:2], p_sh_w)
            R_tgt = self._palm_rot_from_yaw(psi_tgt)
            u_f = R_tgt[:, 0]
            u_p = R_tgt[:, 1]
            p_tgt = p_bottle_waist - 0.105 * u_f - 0.022 * u_p

            s = min(self.stage_t / self.seg_dur, 1.0)
            b = min_jerk(s)
            p_des = (1.0 - b) * self.seg_p0 + b * p_tgt
            p_des[2] += 0.035 * math.sin(math.pi * b)
            v_ff = (p_tgt - self.seg_p0) * (min_jerk_vel_norm(s) / self.seg_dur) if s < 1.0 else np.zeros(3)
            psi_des = self.seg_psi0 + b * _wrap_angle(psi_tgt - self.seg_psi0)
            self.rh_cmd_6 = HAND_OPEN_OPPOSE_6.copy()

            q_next = self._solve_closed_loop_wdls_ik(p_des, v_ff, self._palm_rot_from_yaw(psi_des), raw_state, kp_pos=5.2, kp_rot=3.6)
            self._apply_upper_body_override(q_next, prev_q_ref_10)

            err_3d = float(np.linalg.norm(p_ee_w - p_tgt))
            if (s >= 1.0 and err_3d <= 0.018) or self.stage_t >= self.seg_dur + 0.55:
                self._enter_stage("ALIGN_POCKET", raw_state, dur_base_s=0.95)

        # ---- STAGE 5: ALIGN_POCKET (2-SEGMENT L-GLIDE: FORWARD CLEAR OF BOTTLE, THEN SNUG +u_palm SEAT) ----
        elif self.stage == "ALIGN_POCKET":
            s = min(self.stage_t / self.seg_dur, 1.0)
            if s <= 0.65:
                s1 = s / 0.65
                b1 = min_jerk(s1)
                p_des = (1.0 - b1) * self.seg_p0 + b1 * self.align_p_via
                v_ff = (self.align_p_via - self.seg_p0) * (min_jerk_vel_norm(s1) / (0.65 * self.seg_dur))
            else:
                s2 = (s - 0.65) / 0.35
                b2 = min_jerk(s2)
                p_des = (1.0 - b2) * self.align_p_via + b2 * self.align_p_final
                v_ff = (self.align_p_final - self.align_p_via) * (min_jerk_vel_norm(s2) / (0.35 * self.seg_dur)) if s < 1.0 else np.zeros(3)
            psi_des = self.seg_psi0 + min_jerk(s) * _wrap_angle(self.align_psi - self.seg_psi0)
            self.rh_cmd_6 = HAND_OPEN_OPPOSE_6.copy()

            q_next = self._solve_closed_loop_wdls_ik(p_des, v_ff, self._palm_rot_from_yaw(psi_des), raw_state, kp_pos=5.5, kp_rot=3.8)
            self._apply_upper_body_override(q_next, prev_q_ref_10)

            err_3d = float(np.linalg.norm(p_ee_w - self.align_p_final))
            if (s >= 1.0 and err_3d <= 0.016) or self.stage_t >= self.seg_dur + 0.45:
                self._enter_stage("CLOSE_GRASP", raw_state, dur_base_s=0.85)

        # ---- STAGE 6: CLOSE_GRASP (2-PHASE THUMB-ABDUCTION + THUMB-FLEXION + 4-FINGER CYLINDRICAL WRAP!) ----
        elif self.stage == "CLOSE_GRASP":
            s = min(self.stage_t / self.seg_dur, 1.0)
            if s <= 0.50:
                # Phase B: 4 fingers wrap first (0 -> 0.70) seating bottle in palm; thumb holds opposition (0.88 -> 0.85) & flexes gently (0 -> 0.35)
                b1 = min_jerk(s / 0.50)
                self.rh_cmd_6 = (1.0 - b1) * self.rh_stage_start_6 + b1 * HAND_CLOSE_MID_6
            else:
                # Phase C: thumb abducts to COM center (0.85 -> 0.78) & locks radially (0.35 -> 0.92) opposing 4-finger wrap (0.70 -> 0.92)!
                b2 = min_jerk((s - 0.50) / 0.50)
                self.rh_cmd_6 = (1.0 - b2) * HAND_CLOSE_MID_6 + b2 * HAND_GRASP_FIRM_6

            # Hold rigid palm pose steady while fingers & thumb form balanced 360-deg cylindrical lock
            q_next = self._solve_closed_loop_wdls_ik(
                self.hold_p, np.zeros(3), self._palm_rot_from_yaw(self.hold_psi), raw_state, kp_pos=4.8, kp_rot=3.2
            )
            self._apply_upper_body_override(q_next, prev_q_ref_10)

            tac_sum = float(np.sum(raw_state["tactile_10"][5:10]))
            R_b = ScipyRotation.from_quat(raw_state["bottle_quat_xyzw"]).as_matrix()
            b_up = float(R_b[2, 2])
            d_b = float(np.linalg.norm(p_bottle_waist[:2] - p_ee_w[:2]))
            if int(round(self.stage_t / self.dt)) % 10 == 0:
                print(
                    f"    [Bottle CLOSE t={self.stage_t:.2f}s] tac_sum={tac_sum:.2f}N "
                    f"d_xy={d_b:.3f}m b_up={b_up:.3f} b_z={raw_state['bottle_pos'][2]:.3f}m "
                    f"rh=({self.rh_cmd_6[0]:.2f},{self.rh_cmd_6[1]:.2f},{self.rh_cmd_6[2]:.2f})",
                    flush=True,
                )

            if s >= 0.85 and tac_sum >= 0.5:
                self.tactile_hold_s += self.dt
            if self.tactile_hold_s >= 0.25 or self.stage_t >= self.seg_dur + 0.35:
                self._enter_stage("LIFT", raw_state, dur_base_s=0.95)

        # ---- STAGE 7: LIFT (CLEAN VERTICAL LIFT +15 CM ABOVE TABLETOP & TRAY WALLS) ----
        elif self.stage == "LIFT":
            self.rh_cmd_6 = HAND_GRASP_FIRM_6.copy()
            p_tgt = self.seg_p0.copy()
            p_tgt[2] = TABLE_TOP_Z + 0.205
            s = min(self.stage_t / self.seg_dur, 1.0)
            b = min_jerk(s)
            p_des = (1.0 - b) * self.seg_p0 + b * p_tgt
            v_ff = (p_tgt - self.seg_p0) * (min_jerk_vel_norm(s) / self.seg_dur) if s < 1.0 else np.zeros(3)

            q_next = self._solve_closed_loop_wdls_ik(
                p_des, v_ff, self._palm_rot_from_yaw(self.seg_psi0), raw_state, use_locked_grasp_pt=True, kp_pos=5.2, kp_rot=3.2
            )
            self._apply_upper_body_override(q_next, prev_q_ref_10)

            b_lift = float(raw_state["bottle_pos"][2] - TABLE_TOP_Z)
            if int(round(self.stage_t / self.dt)) % 10 == 0:
                print(
                    f"    [Bottle LIFT t={self.stage_t:.2f}s] b_lift={b_lift:+.3f}m "
                    f"tac_sum={float(np.sum(raw_state['tactile_10'][5:10])):.2f}N",
                    flush=True,
                )

            if self.stage_t >= self.seg_dur:
                if b_lift < 0.035:
                    self.aborted_early = True
                    self.abort_reason = f"bottle_slipped_in_lift(lift={b_lift:.3f})"
                    self.stage = "DONE"
                    return np.concatenate([self.lh_cmd_6, self.rh_cmd_6]), True
                self._enter_stage("TRANSPORT_PLATE", raw_state, dur_base_s=1.35)

        # ---- STAGE 8: TRANSPORT_PLATE (CARRY UPRIGHT OVER CENTER OF LARGE STORAGE TRAY) ----
        elif self.stage == "TRANSPORT_PLATE":
            self.rh_cmd_6 = HAND_GRASP_FIRM_6.copy()
            psi_p = self._compute_approach_yaw(p_plate[:2], p_sh_w)
            p_tgt = np.array([p_plate[0], p_plate[1], TABLE_TOP_Z + 0.195], dtype=np.float64)

            s = min(self.stage_t / self.seg_dur, 1.0)
            b = min_jerk(s)
            p_des = (1.0 - b) * self.seg_p0 + b * p_tgt
            p_des[2] += 0.025 * math.sin(math.pi * b)
            v_ff = (p_tgt - self.seg_p0) * (min_jerk_vel_norm(s) / self.seg_dur) if s < 1.0 else np.zeros(3)
            psi_des = self.seg_psi0 + b * _wrap_angle(psi_p - self.seg_psi0)

            q_next = self._solve_closed_loop_wdls_ik(
                p_des, v_ff, self._palm_rot_from_yaw(psi_des), raw_state, use_locked_grasp_pt=True, kp_pos=5.2, kp_rot=3.0
            )
            self._apply_upper_body_override(q_next, prev_q_ref_10)

            err_xy = float(np.linalg.norm(p_ee_w[:2] - p_plate[:2]))
            if (s >= 1.0 and err_xy <= 0.028) or self.stage_t >= self.seg_dur + 0.50:
                self._enter_stage("LOWER_TO_PLATE", raw_state, dur_base_s=0.90)

        # ---- STAGE 9: LOWER_TO_PLATE (GENTLY SET BOTTLE BASE 1.5 CM ABOVE LARGE TRAY FLOOR) ----
        elif self.stage == "LOWER_TO_PLATE":
            self.rh_cmd_6 = HAND_GRASP_FIRM_6.copy()
            psi_p = self._compute_approach_yaw(p_plate[:2], p_sh_w)
            # Tray floor sits at TABLE_TOP_Z + 0.010; bottle grasp waist is +0.056 -> 0.740 + 0.010 + 0.056 + 0.014 = 0.820m
            # Compensate ~0.012m SONIC Z-droop -> target TABLE_TOP_Z + 0.068m (0.808m) so base rests softly ~1-2cm over floor!
            p_tgt = np.array([p_plate[0], p_plate[1], TABLE_TOP_Z + 0.068], dtype=np.float64)

            s = min(self.stage_t / self.seg_dur, 1.0)
            b = min_jerk(s)
            p_des = (1.0 - b) * self.seg_p0 + b * p_tgt
            v_ff = (p_tgt - self.seg_p0) * (min_jerk_vel_norm(s) / self.seg_dur) if s < 1.0 else np.zeros(3)
            psi_des = self.seg_psi0 + b * _wrap_angle(psi_p - self.seg_psi0)

            q_next = self._solve_closed_loop_wdls_ik(
                p_des, v_ff, self._palm_rot_from_yaw(psi_des), raw_state, use_locked_grasp_pt=True, kp_pos=5.2, kp_rot=3.0
            )
            self._apply_upper_body_override(q_next, prev_q_ref_10)

            b_above_floor = float(raw_state["bottle_pos"][2] - (TABLE_TOP_Z + 0.010))
            if (s >= 1.0 and b_above_floor <= 0.040) or self.stage_t >= self.seg_dur + 0.40:
                self._enter_stage("RELEASE", raw_state, dur_base_s=0.70)

        # ---- STAGE 10: RELEASE (THUMB-FIRST UNCLAMP -> 4-FINGER UNWRAP -> ZERO TOPPLE!) ----
        elif self.stage == "RELEASE":
            s = min(self.stage_t / self.seg_dur, 1.0)
            if s <= 0.45:
                # First open thumb flexion completely & abduct slightly out to release radial clamp cleanly
                b1 = min_jerk(s / 0.45)
                self.rh_cmd_6 = (1.0 - b1) * self.rh_stage_start_6 + b1 * HAND_RELEASE_THUMB_6
            else:
                # Then smoothly unwrap all 4 fingers straight forward
                b2 = min_jerk((s - 0.45) / 0.55)
                self.rh_cmd_6 = (1.0 - b2) * HAND_RELEASE_THUMB_6 + b2 * HAND_RELEASE_OPEN_6

            q_next = self._solve_closed_loop_wdls_ik(
                self.seg_p0, np.zeros(3), self._palm_rot_from_yaw(self.seg_psi0), raw_state, use_locked_grasp_pt=True, kp_pos=4.4, kp_rot=2.8
            )
            self._apply_upper_body_override(q_next, prev_q_ref_10)

            if self.stage_t >= self.seg_dur + 0.20:
                self._enter_stage("RETREAT", raw_state, dur_base_s=0.85)

        # ---- STAGE 11: RETREAT (PURE BACKWARD SLIDE ALONG -u_finger + SLIGHT RIGHT CLEARANCE -> ZERO BUMP!) ----
        elif self.stage == "RETREAT":
            self.rh_cmd_6 = HAND_RELEASE_OPEN_6.copy()
            R_r = self._palm_rot_from_yaw(self.seg_psi0)
            u_f = R_r[:, 0]
            u_p = R_r[:, 1]
            p_tgt = self.seg_p0 - 0.145 * u_f - 0.045 * u_p + np.array([0.0, 0.0, 0.045], dtype=np.float64)

            s = min(self.stage_t / self.seg_dur, 1.0)
            b = min_jerk(s)
            p_des = (1.0 - b) * self.seg_p0 + b * p_tgt
            v_ff = (p_tgt - self.seg_p0) * (min_jerk_vel_norm(s) / self.seg_dur) if s < 1.0 else np.zeros(3)

            q_next = self._solve_closed_loop_wdls_ik(
                p_des, v_ff, self._palm_rot_from_yaw(self.seg_psi0), raw_state, use_locked_grasp_pt=True, kp_pos=4.6, kp_rot=2.6
            )
            self._apply_upper_body_override(q_next, prev_q_ref_10)

            if self.stage_t >= self.seg_dur + 0.20:
                self._enter_stage("FINAL_SETTLE", raw_state, dur_base_s=0.65)

        # ---- STAGE 12: FINAL_SETTLE ----
        elif self.stage == "FINAL_SETTLE":
            self.rh_cmd_6 = HAND_RELAXED_6.copy()
            q_next = self._solve_closed_loop_wdls_ik(
                self.seg_p0, np.zeros(3), self._palm_rot_from_yaw(self.seg_psi0), raw_state, use_locked_grasp_pt=True, kp_pos=3.2, kp_rot=2.0
            )
            self._apply_upper_body_override(q_next, prev_q_ref_10)
            if self.stage_t >= self.seg_dur:
                self.stage = "DONE"
                return np.concatenate([self.lh_cmd_6, self.rh_cmd_6]), True

        return np.concatenate([self.lh_cmd_6, self.rh_cmd_6]), False
