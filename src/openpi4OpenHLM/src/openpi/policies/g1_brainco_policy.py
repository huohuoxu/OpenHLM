"""Policy input/output transforms for Unitree G1 + BrainCo Revo2 dual-expert VLA (46-D / U8 44-D)."""

from __future__ import annotations

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model
from openpi.policies import brainco_layout


def make_g1_brainco_example() -> dict:
    """Create a synthetic 46-D input example for G1 + BrainCo policy testing."""
    return {
        "observation/head_image_left": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/left_wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/right_wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/state": np.random.rand(brainco_layout.TOTAL_DIM).astype(np.float32),
        "prompt": "pick up the apple and place it in the basket",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class G1BraincoInputs(transforms.DataTransformFn):
    """Convert dataset or online robot observations into dual-expert model inputs (46-D or 56-D with tactile)."""

    model_type: _model.ModelType
    accept_u8_44d_state: bool = True
    hand_low: float = 0.0
    hand_high: float = 0.8

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/head_image_left"])
        left_wrist_image = _parse_image(data["observation/left_wrist_image"])
        right_wrist_image = _parse_image(data["observation/right_wrist_image"])

        has_head_camera = np.any(base_image > 0)

        state = np.asarray(data["observation/state"], dtype=np.float32)
        if self.accept_u8_44d_state and state.shape[-1] in (44, 54):
            state = brainco_layout.state_u8_to_dual46(state, hand_low=self.hand_low, hand_high=self.hand_high)

        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": left_wrist_image,
                "right_wrist_0_rgb": right_wrist_image,
            },
            "image_mask": {
                "base_0_rgb": np.bool_(has_head_camera),
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)

        if "action_loss_mask" in data and data["action_loss_mask"] is not None:
            inputs["action_loss_mask"] = np.asarray(data["action_loss_mask"], dtype=np.float32)

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        if "observation/last_action" in data:
            inputs["last_action"] = np.asarray(data["observation/last_action"], dtype=np.float32)

        return inputs


@dataclasses.dataclass(frozen=True)
class G1BraincoOutputs(transforms.DataTransformFn):
    """Extract 46-D dual-expert actions (and optionally convert directly to U8 44-D deployment contract)."""

    output_u8_44d: bool = False

    def __call__(self, data: dict) -> dict:
        actions_46 = np.asarray(data["actions"][:, : brainco_layout.TOTAL_DIM], dtype=np.float32)
        if self.output_u8_44d:
            return {
                "actions": brainco_layout.action46_to_u8_44(actions_46),
                "actions_46": actions_46,
            }
        return {"actions": actions_46}
