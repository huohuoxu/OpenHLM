"""Direct 50 Hz BrainCo Revo2 12-DoF Hand Driver for Hand Action Expert outputs.

Strictly decoupled from SONIC Whole-Body Control:
  - Input:  30 Hz action chunk [H, 12] from Hand Action Expert (`actions[:, 34:46]`)
            in Stark SDK normalized units [0.0 = open, 1.0 = closed]
            order: left[thumb_oc, thumb_lat, index, middle, ring, little],
                   right[thumb_oc, thumb_lat, index, middle, ring, little].
  - Output: 50 Hz active joint position targets (rad) scaled by REVO2_UPPER_LIMITS_RAD
            driving Isaac Lab `revo2_hands_active` actuators directly
            (10 distal finger joints follow automatically via USD PhysxMimicJointAPI).
"""

from __future__ import annotations

import math
import numpy as np

from isaac_sim4OpenHLM.config.g1_edu_u8_revo2_cfg import REVO2_UPPER_LIMITS_RAD

REVO2_UPPER_LIMITS_12 = np.concatenate(
    [REVO2_UPPER_LIMITS_RAD, REVO2_UPPER_LIMITS_RAD]
).astype(np.float64)


def stark_norm_to_revo2_rad_12(hand_norm_12: np.ndarray) -> np.ndarray:
    """Convert Stark normalized [0.0=open, 1.0=closed] (..., 12) -> physical radians (..., 12)."""
    arr = np.clip(np.asarray(hand_norm_12, dtype=np.float64), 0.0, 1.0)
    if arr.shape[-1] != 12:
        raise ValueError(f"Expected last dim == 12, got {arr.shape}")
    return arr * REVO2_UPPER_LIMITS_12


def revo2_rad_to_stark_norm_12(left_rad_6: np.ndarray, right_rad_6: np.ndarray) -> np.ndarray:
    """Convert Isaac Sim measured finger joint angles (rad) -> Stark normalized [0.0, 1.0] (12,)."""
    lh = np.asarray(left_rad_6, dtype=np.float64).reshape(6)
    rh = np.asarray(right_rad_6, dtype=np.float64).reshape(6)
    rad_12 = np.concatenate([lh, rh])
    return np.clip(rad_12 / REVO2_UPPER_LIMITS_12, 0.0, 1.0).astype(np.float32)


class Revo2DirectHandDriver:
    """30 Hz -> 50 Hz resampling & cross-fade driver for Hand Action Expert 12-D outputs."""

    def __init__(self, control_hz: float = 50.0):
        self.control_hz = float(control_hz)
        self._seq_norm_50hz: np.ndarray = np.zeros((1, 12), dtype=np.float64)
        self._cursor: int = 0

    def reset(self, init_hand_norm_12: np.ndarray | None = None) -> None:
        if init_hand_norm_12 is None:
            q0 = np.zeros((1, 12), dtype=np.float64)
        else:
            q0 = np.clip(np.asarray(init_hand_norm_12, dtype=np.float64).reshape(1, 12), 0.0, 1.0)
        self._seq_norm_50hz = q0
        self._cursor = 0

    @property
    def current_target_norm_12(self) -> np.ndarray:
        idx = min(self._cursor, self._seq_norm_50hz.shape[0] - 1)
        return self._seq_norm_50hz[idx].copy()

    def set_hand_chunk_12(
        self,
        hand_norm_seq_12: np.ndarray,
        *,
        chunk_fps: float = 30.0,
        blend_frames: int = 5,
    ) -> np.ndarray:
        """Accept [H, 12] Stark normalized [0, 1] trajectory from Hand Action Expert,
        resample 30 Hz -> 50 Hz, and cross-fade smoothly from current hand cursor.
        Returns resampled [T_50hz, 12] normalized sequence.
        """
        raw = np.clip(np.asarray(hand_norm_seq_12, dtype=np.float64), 0.0, 1.0)
        if raw.ndim == 1:
            raw = raw.reshape(1, 12)
        if raw.shape[-1] != 12:
            raise ValueError(f"Expected hand chunk shape [H, 12], got {raw.shape}")

        h = raw.shape[0]
        if h == 1:
            new_50 = raw.copy()
        else:
            n50 = max(2, int(round((h - 1) * (self.control_hz / float(chunk_fps)))) + 1)
            new_50 = np.empty((n50, 12), dtype=np.float64)
            scale = float(chunk_fps) / self.control_hz
            for f50 in range(n50):
                f_src = f50 * scale
                f0 = min(int(math.floor(f_src)), h - 1)
                f1 = min(f0 + 1, h - 1)
                alpha = f_src - math.floor(f_src)
                new_50[f50] = (1.0 - alpha) * raw[f0] + alpha * raw[f1]

        # Smooth cross-fade from previous cursor over `blend_frames` ticks
        if blend_frames > 0 and self._seq_norm_50hz.shape[0] > 0:
            old_t = self._seq_norm_50hz.shape[0]
            n_blend = min(blend_frames, new_50.shape[0])
            for f in range(n_blend):
                w_new = (f + 1) / float(n_blend + 1)
                f_old = min(self._cursor + f, old_t - 1)
                new_50[f] = (1.0 - w_new) * self._seq_norm_50hz[f_old] + w_new * new_50[f]

        self._seq_norm_50hz = np.clip(new_50, 0.0, 1.0)
        self._cursor = 0
        return self._seq_norm_50hz

    def step_50hz(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance 1 tick (50 Hz) and return `(left_rad_6, right_rad_6, target_norm_12)`."""
        idx = min(self._cursor, self._seq_norm_50hz.shape[0] - 1)
        norm_12 = self._seq_norm_50hz[idx].copy()
        rad_12 = stark_norm_to_revo2_rad_12(norm_12)
        self._cursor = min(self._cursor + 1, self._seq_norm_50hz.shape[0] - 1)
        return rad_12[:6], rad_12[6:12], norm_12
