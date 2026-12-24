from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._action_normalizer = self._find_action_normalizer(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._model.requires_grad_(False)
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @staticmethod
    def _find_action_normalizer(transforms_seq: Sequence[_transforms.DataTransformFn]):
        def _walk(items):
            for t in items:
                if isinstance(t, _transforms.Normalize) and t.norm_stats is not None and "actions" in t.norm_stats:
                    return t
                if hasattr(t, "transforms"):
                    found = _walk(t.transforms)
                    if found is not None:
                        return found
            return None
        return _walk(transforms_seq)

    def _normalize_action_prefix(self, action_prefix: np.ndarray) -> np.ndarray:
        ap = np.asarray(action_prefix, dtype=np.float32)
        norm = self._action_normalizer
        if norm is None or norm.norm_stats is None or "actions" not in norm.norm_stats:
            return ap
        stats = norm.norm_stats["actions"]
        if norm.use_quantiles:
            return np.asarray(norm._normalize_quantile(ap, stats), dtype=np.float32)  # noqa: SLF001
        return np.asarray(norm._normalize(ap, stats), dtype=np.float32)  # noqa: SLF001

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None, **kwargs) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        # Handle RTC kwargs (normalize physical action_prefix into model space!)
        rtc_kwargs = {}
        if "inference_delay" in kwargs:
            rtc_kwargs["inference_delay"] = kwargs.pop("inference_delay")
        if "execution_horizon" in kwargs:
            rtc_kwargs["execution_horizon"] = kwargs.pop("execution_horizon")
        if "max_guidance_weight" in kwargs:
            rtc_kwargs["max_guidance_weight"] = float(kwargs.pop("max_guidance_weight"))
        if "rtc_schedule" in kwargs:
            rtc_kwargs["rtc_schedule"] = str(kwargs.pop("rtc_schedule"))
        if "action_prefix" in kwargs:
            action_prefix = kwargs.pop("action_prefix")
            if action_prefix is not None:
                ap_norm = self._normalize_action_prefix(np.asarray(action_prefix, dtype=np.float32))
                if ap_norm.ndim == 2:
                    ap_norm = ap_norm[None, ...]
                if self._is_pytorch_model:
                    action_prefix = torch.from_numpy(ap_norm).float().to(self._pytorch_device)
                else:
                    action_prefix = jnp.asarray(ap_norm)
            rtc_kwargs["action_prefix"] = action_prefix

        if "num_steps" in kwargs and kwargs["num_steps"] is not None:
            kwargs["num_steps"] = max(1, min(30, int(kwargs["num_steps"])))

        # Add any additional kwargs (e.g., dynamic num_steps, RTC kwargs)
        sample_kwargs.update(kwargs)
        sample_kwargs.update(rtc_kwargs)

        observation = _model.Observation.from_dict(inputs)
        if self._is_pytorch_model and torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        if self._is_pytorch_model and torch.cuda.is_available():
            torch.cuda.synchronize()
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        # Propagate last_action so output transforms (e.g. AbsoluteActions) can use it.
        # Strip the batch dimension [0] that was added before inference (matching how
        # other outputs are handled via x[0, ...] above).
        if "last_action" in inputs:
            last_action = inputs["last_action"]
            if isinstance(last_action, torch.Tensor):
                last_action = last_action[0].detach().cpu().numpy()
            else:
                last_action = np.asarray(last_action[0])
            outputs["last_action"] = last_action

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
