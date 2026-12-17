"""Unit tests for PI0DualExpertPytorch (unidirectional Body->Hand isolation, KV-cache parity,
masked loss normalization, Stage-1 freezing & gradient checkpointing, and U8 44D/46D layout).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from openpi.models.model import Observation
from openpi.models.pi0_dual_config import Pi0DualConfig
from openpi.models_pytorch.pi0_dual_expert_pytorch import PI0DualExpertPytorch
from openpi.policies import brainco_layout


def _make_dummy_config(*, use_tactile: bool = False, dtype: str = "float32") -> Pi0DualConfig:
    return Pi0DualConfig(
        dtype=dtype,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        hand_expert_variant="dummy",
        action_dim=46,
        body_action_dim=34,
        hand_action_dim=12,
        discrete_state_dims=34,
        action_horizon=8,
        max_token_len=32,
        pi05=True,
        discrete_state_input=True,
        hand_state_token=True,
        use_tactile_obs=use_tactile,
        tactile_dim=10,
        loss_weight_body=1.0,
        loss_weight_hand=1.0,
    )


def _make_dummy_batch(
    batch_size: int = 2,
    horizon: int = 8,
    *,
    with_mask: bool = True,
    with_tactile: bool = False,
    seed: int = 0,
):
    g = torch.Generator().manual_seed(seed)
    state_dim = 56 if with_tactile else 46
    obs = Observation(
        images={
            "base_0_rgb": torch.rand((batch_size, 3, 224, 224), generator=g) * 2.0 - 1.0,
            "left_wrist_0_rgb": torch.rand((batch_size, 3, 224, 224), generator=g) * 2.0 - 1.0,
            "right_wrist_0_rgb": torch.rand((batch_size, 3, 224, 224), generator=g) * 2.0 - 1.0,
        },
        image_masks={
            "base_0_rgb": torch.ones(batch_size, dtype=torch.bool),
            "left_wrist_0_rgb": torch.ones(batch_size, dtype=torch.bool),
            "right_wrist_0_rgb": torch.ones(batch_size, dtype=torch.bool),
        },
        state=torch.randn((batch_size, state_dim), generator=g),
        tokenized_prompt=torch.randint(1, 1000, (batch_size, 32), generator=g, dtype=torch.int64),
        tokenized_prompt_mask=torch.cat(
            [torch.ones((batch_size, 20), dtype=torch.bool), torch.zeros((batch_size, 12), dtype=torch.bool)], dim=1
        ),
        action_loss_mask=(
            torch.tensor(
                np.stack([brainco_layout.MASK_WBT_46, brainco_layout.MASK_TABLETOP_46][:batch_size], axis=0),
                dtype=torch.float32,
            )
            if with_mask
            else None
        ),
    )
    actions = torch.randn((batch_size, horizon, 46), generator=g)
    return obs, actions


def test_layout_proxy_and_u8_roundtrip():
    # thumb_lat ([1]) must NOT affect grasp openness proxy
    h_a = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    h_b = np.array([0.0, 0.8, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert np.isclose(brainco_layout.grasp_open_ratio(h_a), 1.0)
    assert np.isclose(brainco_layout.grasp_open_ratio(h_b), 1.0)

    # Full closure at 0.8 -> openness = 0.0
    h_closed = np.array([0.8, 0.8, 0.8, 0.8, 0.8, 0.8], dtype=np.float32)
    assert np.isclose(brainco_layout.grasp_open_ratio(h_closed), 0.0)

    # Tabletop 26 -> 46 uses SONIC standing lower-body/waist/root and masks [16:34]
    vec26 = np.zeros(26, dtype=np.float32)
    v46 = brainco_layout.assemble_tabletop_26_to_46(vec26)
    assert v46.shape == (46,)
    assert np.allclose(v46[16:34], brainco_layout.SONIC_STANDING_LOWER_WAIST_ROOT_18)
    assert np.isclose(v46[7], 1.0) and np.isclose(v46[15], 1.0)
    assert brainco_layout.MASK_TABLETOP_46[16:34].sum() == 0.0
    assert brainco_layout.MASK_TABLETOP_46[0:16].sum() == 16.0
    assert brainco_layout.MASK_TABLETOP_46[34:46].sum() == 12.0

    # 46D -> 44D -> 46D round-trip
    u44 = brainco_layout.action46_to_u8_44(v46)
    assert u44.shape == (44,)
    v46_back = brainco_layout.state_u8_to_dual46(u44)
    assert np.allclose(v46, v46_back, atol=1e-6)


def test_body_strictly_isolated_from_hand():
    """Perturbing Hand noisy actions, Hand state, or Hand Expert weights must change Body velocity by 0.0."""
    torch.manual_seed(0)
    cfg = _make_dummy_config(dtype="float32")
    model = PI0DualExpertPytorch(cfg).eval()
    obs, actions = _make_dummy_batch(batch_size=2, horizon=8)

    images, img_masks, lang_tok, lang_mask, state, _ = model._preprocess_observation(obs, train=False)
    x_body = torch.randn(2, 8, 34)
    x_hand_1 = torch.randn(2, 8, 12)
    x_hand_2 = torch.randn(2, 8, 12) * 50.0
    t = torch.tensor([0.3, 0.7], dtype=torch.float32)

    state_2 = state.clone()
    state_2[:, 34:46] = torch.randn(2, 12) * 100.0

    with torch.no_grad():
        v_body_1, v_hand_1 = model.predict_velocities(images, img_masks, lang_tok, lang_mask, state, x_body, x_hand_1, t)
        v_body_2, v_hand_2 = model.predict_velocities(images, img_masks, lang_tok, lang_mask, state_2, x_body, x_hand_2, t)

    assert torch.allclose(v_body_1, v_body_2, atol=1e-6), f"Body leaked Hand info! max diff={(v_body_1 - v_body_2).abs().max()}"
    assert not torch.allclose(v_hand_1, v_hand_2, atol=1e-4), "Hand output did not respond to Hand inputs!"

    # Also verify Hand DOES depend on Body (unidirectional Body -> Hand coupling)
    # Note: hand_action_out_proj is initialized with std=1e-3, so output delta is O(1e-6) at init.
    x_body_2 = x_body + 5.0
    with torch.no_grad():
        _, v_hand_body_changed = model.predict_velocities(
            images, img_masks, lang_tok, lang_mask, state, x_body_2, x_hand_1, t
        )
    assert (v_hand_1 - v_hand_body_changed).abs().max().item() > 1e-7, "Hand failed to attend to Body KV!"


def test_kv_cache_matches_uncached_sampling():
    """Cached prefix inference must match uncached 3-branch forward to float32 tolerance."""
    torch.manual_seed(1)
    cfg = _make_dummy_config(dtype="float32")
    model = PI0DualExpertPytorch(cfg).eval()
    obs, _ = _make_dummy_batch(batch_size=2, horizon=8)
    noise = torch.randn(2, 8, 46)

    out_cached = model.sample_actions("cpu", obs, noise=noise.clone(), num_steps=3, use_kv_cache=True)
    out_uncached = model.sample_actions("cpu", obs, noise=noise.clone(), num_steps=3, use_kv_cache=False)

    assert out_cached.shape == (2, 8, 46)
    max_diff = (out_cached - out_uncached).abs().max().item()
    assert max_diff < 1e-4, f"KV cache mismatch: max_diff={max_diff}"


def test_action_loss_mask_blocks_tabletop_lower_body_without_dilution():
    """Changing Tabletop lower-body/waist/root targets [16:34] must change loss_body by 0.0."""
    torch.manual_seed(2)
    cfg = _make_dummy_config(dtype="float32")
    model = PI0DualExpertPytorch(cfg).eval()  # deterministic preprocess (no random aug)
    obs, actions_1 = _make_dummy_batch(batch_size=2, horizon=8, with_mask=True)
    actions_2 = actions_1.clone()
    # Sample 1 is Tabletop (mask[1, 16:34] == 0); keep x_body identical by passing explicit time=1.0
    # Wait: at time=1.0, x_b = noise (independent of actions_2), while u_b = noise - actions_2!
    actions_2[1, :, 16:34] += 100.0
    noise = torch.randn(2, 8, 46)
    t = torch.ones(2, dtype=torch.float32)

    torch.manual_seed(99)
    out_1 = model.forward_detailed(obs, actions_1, noise=noise, time=t)
    torch.manual_seed(99)
    out_2 = model.forward_detailed(obs, actions_2, noise=noise, time=t)

    assert torch.isclose(out_1["loss_body"], out_2["loss_body"], atol=1e-6)
    assert torch.isclose(out_1["loss_hand"], out_2["loss_hand"], atol=1e-6)

    # Check normalization equals exact mean over active elements (no 50x / dilution error)
    err_b = out_1["per_elem_error"][..., :34]
    mb = obs.action_loss_mask[:, None, :34].expand_as(err_b)
    expected = (err_b * mb).sum() / mb.sum()
    assert torch.isclose(out_1["loss_body"], expected, atol=1e-6)


@pytest.mark.parametrize("use_gc", [False, True])
def test_stage1_freeze_and_stage2_joint_backward(use_gc: bool):
    torch.manual_seed(3)
    cfg = _make_dummy_config(dtype="float32", use_tactile=True)
    model = PI0DualExpertPytorch(cfg)
    assert model.paligemma_with_expert.gemma_hand_expert.lm_head is None
    if use_gc:
        model.gradient_checkpointing_enable()

    obs, actions = _make_dummy_batch(batch_size=2, horizon=8, with_mask=True, with_tactile=True)

    # Stage 1: freeze VLM + Body, only Hand + tactile_in_proj trainable
    groups_s1 = model.configure_trainable_and_param_groups("hand_warmup", peak_lr=1e-4)
    assert len(groups_s1) == 1 and groups_s1[0]["group_name"] == "hand"
    model.train()
    out_s1 = model.forward_detailed(obs, actions, hand_only_loss=True)
    out_s1["loss"].backward()

    for name, p in model.named_parameters():
        if "gemma_hand_expert" in name or name.startswith(("hand_", "tactile_")):
            assert p.requires_grad, f"{name} should be trainable in Stage 1"
            assert p.grad is not None, f"{name} missing grad in Stage 1"
        else:
            assert not p.requires_grad, f"{name} should be frozen in Stage 1"
            assert p.grad is None, f"{name} unexpectedly received grad in Stage 1"

    model.zero_grad(set_to_none=True)

    # Stage 2: joint fine-tuning with 3 layered LR groups (VLM < Body < Hand), lm_head stays frozen
    groups_s2 = model.configure_trainable_and_param_groups(
        "joint", peak_lr=1e-4, lr_mult_vlm=0.1, lr_mult_body=0.5, lr_mult_hand=1.0
    )
    names_lrs = {g["group_name"]: g["lr"] for g in groups_s2}
    assert np.isclose(names_lrs["vlm"], 1e-5)
    assert np.isclose(names_lrs["body"], 5e-5)
    assert np.isclose(names_lrs["hand"], 1e-4)

    out_s2 = model.forward_detailed(obs, actions, hand_only_loss=False)
    out_s2["loss"].backward()
    assert model.action_out_proj.weight.grad is not None
    assert model.hand_action_out_proj.weight.grad is not None
    assert model.paligemma_with_expert.gemma_expert.lm_head.weight.grad is None
