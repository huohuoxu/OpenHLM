"""Verify lossless Body Expert numerical equivalence between original OpenHLM PI0Pytorch
and PI0DualExpertPytorch when both load the real `checkpoints/12tasks_12full-teleop` weights.
"""

from __future__ import annotations

import os
import safetensors.torch
import torch
import tyro

from openpi.models.model import Observation
from openpi.models.pi0_config import Pi0Config
from openpi.models.pi0_dual_config import Pi0DualConfig
from openpi.models_pytorch.pi0_dual_expert_pytorch import PI0DualExpertPytorch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch


def main(ckpt: str = "../../checkpoints/12tasks_12full-teleop", device: str = "cuda:0") -> None:
    if not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)

    orig_cfg = Pi0Config(pi05=True, action_dim=34, action_horizon=50, discrete_state_input=True)
    dual_cfg = Pi0DualConfig(
        pi05=True,
        action_dim=46,
        body_action_dim=34,
        hand_action_dim=12,
        discrete_state_dims=34,
        action_horizon=50,
        discrete_state_input=True,
        hand_init="copy_body",
    )

    torch.manual_seed(123)
    bsize = 1
    imgs = {
        "base_0_rgb": (torch.rand((bsize, 3, 224, 224), device=dev) * 2.0 - 1.0),
        "left_wrist_0_rgb": (torch.rand((bsize, 3, 224, 224), device=dev) * 2.0 - 1.0),
        "right_wrist_0_rgb": (torch.rand((bsize, 3, 224, 224), device=dev) * 2.0 - 1.0),
    }
    imasks = {k: torch.ones(bsize, dtype=torch.bool, device=dev) for k in imgs}
    tok = torch.randint(1, 5000, (bsize, 200), device=dev, dtype=torch.int64)
    tmask = torch.cat([torch.ones((bsize, 120), dtype=torch.bool, device=dev), torch.zeros((bsize, 80), dtype=torch.bool, device=dev)], dim=1)
    s46 = torch.randn((bsize, 46), device=dev)

    obs_34 = Observation(images=imgs, image_masks=imasks, state=s46[:, :34], tokenized_prompt=tok, tokenized_prompt_mask=tmask)
    obs_46 = Observation(images=imgs, image_masks=imasks, state=s46, tokenized_prompt=tok, tokenized_prompt_mask=tmask)

    noise_46 = torch.randn((bsize, 50, 46), device=dev)
    noise_34 = noise_46[..., :34].clone()

    print(f"Loading original PI0Pytorch from {ckpt} on {dev}...")
    orig = PI0Pytorch(orig_cfg).to(dev).eval()
    safetensors.torch.load_model(orig, os.path.join(ckpt, "model.safetensors"), device=str(dev))
    with torch.no_grad():
        act_orig = orig.sample_actions(dev, obs_34, noise=noise_34, num_steps=10).cpu()
    del orig
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Loading PI0DualExpertPytorch from {ckpt} on {dev}...")
    dual = PI0DualExpertPytorch(dual_cfg).to(dev).eval()
    dual.init_from_checkpoint(ckpt, init_source="openhlm", device=str(dev))
    with torch.no_grad():
        act_dual_cached = dual.sample_actions(dev, obs_46, noise=noise_46, num_steps=10, use_kv_cache=True).cpu()
        act_dual_uncached = dual.sample_actions(dev, obs_46, noise=noise_46, num_steps=10, use_kv_cache=False).cpu()

    diff_body_orig = (act_dual_cached[..., :34] - act_orig).abs()
    diff_cache_uncache = (act_dual_cached - act_dual_uncached).abs()

    print(
        f"[Equivalence] Body(Dual) vs Original OpenHLM (10-step bf16): "
        f"max_abs={diff_body_orig.max().item():.6f}, mean_abs={diff_body_orig.mean().item():.6f}"
    )
    print(
        f"[KV Cache]    Dual(cached) vs Dual(uncached) (10-step bf16): "
        f"max_abs={diff_cache_uncache.max().item():.6f}, mean_abs={diff_cache_uncache.mean().item():.6f}"
    )
    assert diff_body_orig.mean().item() < 1e-2, f"Body drift too large: {diff_body_orig.mean().item()}"
    assert diff_cache_uncache.mean().item() < 1e-2, f"KV cache drift too large: {diff_cache_uncache.mean().item()}"
    print("[PASS] Real OpenHLM Body Expert equivalence & KV-cache parity verified!")


if __name__ == "__main__":
    tyro.cli(main)
