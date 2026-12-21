"""Configuration for Dual-Action-Expert (Body 34D + Hand 12D) Pi0.5 VLA model."""

from __future__ import annotations

import dataclasses
from typing import Literal

import safetensors.torch
from typing_extensions import override

import openpi.models.gemma as _gemma
from openpi.models import model as _model
from openpi.models.pi0_config import Pi0Config


@dataclasses.dataclass(frozen=True)
class Pi0DualConfig(Pi0Config):
    """Pi0.5 configuration extended with a second Mixture-of-Transformers Hand Action Expert.

    - VLM discrete state uses ONLY the first `discrete_state_dims` (34) dims to remain 100%
      distribution-compatible with OpenHLM checkpoints.
    - Body Expert keeps `body_action_dim = 34` (with indices 7 & 15 carrying 5-finger grasp openness proxies).
    - Hand Expert predicts `hand_action_dim = 12` conditioned on VLM + Body Expert per-layer KV states
      (unidirectional Body -> Hand attention) plus a continuous `hand_state_proj` token from `state[:, 34:46]`.
    """

    action_dim: int = 46
    body_action_dim: int = 34
    hand_action_dim: int = 12
    discrete_state_dims: int = 34
    pi05: bool = True

    hand_expert_variant: _gemma.Variant = "gemma_300m"
    hand_init: Literal["copy_body", "random"] = "copy_body"
    hand_state_token: bool = True

    # Extensible hook for Revo2 10-D fingertip normal tactile forces (state[:, 46:56])
    use_tactile_obs: bool = False
    tactile_dim: int = 10

    loss_weight_body: float = 1.0
    loss_weight_hand: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if self.action_dim != self.body_action_dim + self.hand_action_dim:
            raise ValueError(
                f"action_dim ({self.action_dim}) must equal body_action_dim ({self.body_action_dim}) "
                f"+ hand_action_dim ({self.hand_action_dim})"
            )

    @override
    def load_pytorch(self, train_config, weight_path: str):
        import torch
        from openpi.models_pytorch.pi0_dual_expert_pytorch import PI0DualExpertPytorch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        with torch.device(device):
            model = PI0DualExpertPytorch(config=self)
        if device == "cuda" and getattr(self, "dtype", "bfloat16") == "bfloat16":
            model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
        safetensors.torch.load_model(model, weight_path, device=device)
        return model

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        obs_spec, act_spec = super().inputs_spec(batch_size=batch_size)
        if self.use_tactile_obs:
            import jax
            import jax.numpy as jnp

            state_dim = self.action_dim + self.tactile_dim
            obs_spec = dataclasses.replace(
                obs_spec,
                state=jax.ShapeDtypeStruct([batch_size, state_dim], jnp.float32),
            )
        return obs_spec, act_spec
