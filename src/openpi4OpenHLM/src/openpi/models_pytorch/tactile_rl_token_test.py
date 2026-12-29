"""Unit tests for Whole-Body RL Token Encoder-Decoder, TactileNormalizer, index contracts,
and Stage-2 28-D strictly causal 1D-CNN + Reference Action Dropout."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from openpi.models_pytorch.tactile_rl_token import (
    HAND_DUAL46_SLICE,
    WRIST_DUAL46_IDX_6,
    WRIST_HW6_TO_ISAACLAB_IDX,
    WRIST_HW_IDX_6,
    RLTokenEncoder,
    RLTokenFutureDecoder,
    TactileNormalizer,
    compute_stage1_rlt_loss,
    extract_ee18_from_dual46,
    pool_vlm_prefix_wholebody,
)


def test_tactile_normalizer_deadzone_and_monotonicity():
    norm = TactileNormalizer(f_noise=0.05, f0=0.5, f_q95=4.0)
    raw = np.array([0.0, 0.02, 0.05, 0.55, 2.0, 4.05, 20.0], dtype=np.float32)
    out = norm.normalize_np(raw)
    assert out[0] == 0.0 and out[1] == 0.0 and out[2] == 0.0
    assert np.all(np.diff(out[2:]) >= 0.0)
    assert abs(float(out[5]) - 1.0) < 1e-5
    assert float(out[6]) == 1.0

    out_t = norm.normalize_torch(torch.from_numpy(raw)).numpy()
    np.testing.assert_allclose(out, out_t, atol=1e-6)

    fitted = TactileNormalizer.fit_from_arrays([np.array([[0.0, 0.01, 2.5, 6.0]], dtype=np.float32)])
    assert fitted.f_q95 >= 1.0


def test_wrist_index_contracts_between_mujoco_and_isaaclab():
    # Exact SONIC mapping from g1_edu_u8_revo2_cfg.py
    mujoco_to_isaaclab_29 = np.array(
        [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28],
        dtype=np.int64,
    )
    isaaclab_to_mujoco_29 = np.array(
        [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28],
        dtype=np.int64,
    )
    # Check WRIST_HW_IDX_6 maps bijectively to WRIST_HW6_TO_ISAACLAB_IDX
    q_mj = np.arange(29, dtype=np.float64)
    q_il = q_mj[mujoco_to_isaaclab_29]
    np.testing.assert_array_equal(q_il[list(WRIST_HW6_TO_ISAACLAB_IDX)], np.array(WRIST_HW_IDX_6, dtype=np.float64))
    q_mj_rt = q_il[isaaclab_to_mujoco_29]
    np.testing.assert_array_equal(q_mj_rt[list(WRIST_HW_IDX_6)], np.array(WRIST_HW_IDX_6, dtype=np.float64))

    # Check 46-D -> 18-D extraction order [hand_12, wrist_6]
    a46 = np.arange(46, dtype=np.float32)
    ee18 = extract_ee18_from_dual46(a46)
    assert ee18.shape == (18,)
    np.testing.assert_array_equal(ee18[:12], a46[HAND_DUAL46_SLICE])
    np.testing.assert_array_equal(ee18[12:], a46[list(WRIST_DUAL46_IDX_6)])


def test_wholebody_prefix_pool_and_rlt_encoder_decoder_backward():
    torch.manual_seed(0)
    B, L_lang = 2, 64
    prefix_out = torch.randn(B, 768 + L_lang, 2048)
    prefix_mask = torch.ones(B, 768 + L_lang, dtype=torch.bool)
    prefix_mask[0, 768 + 40 :] = False
    prefix_mask[1, 768 + 52 :] = False

    p_compact, p_mask = pool_vlm_prefix_wholebody(prefix_out, prefix_mask, trim_trailing_pad=True)
    assert p_compact.shape == (B, 192 + 52, 2048)
    assert p_mask.shape == (B, 192 + 52)
    assert not bool(p_mask[0, 192 + 40 :].any())

    body_out = torch.randn(B, 50, 1024)
    hand_out = torch.randn(B, 51, 1024)

    enc = RLTokenEncoder(vlm_dim=2048, body_dim=1024, hand_dim=1024, d_model=256, rlt_dim=64)
    dec = RLTokenFutureDecoder(rlt_dim=64, d_model=256, horizon=50, tactile_dim=10, ee_dim=18)

    e_rl = enc(p_compact, p_mask, body_out, hand_out)
    assert e_rl.shape == (B, 64)
    assert float(e_rl.abs().max()) <= 1.0 + 1e-6

    pred_tac, pred_ee18 = dec(e_rl)
    assert pred_tac.shape == (B, 50, 10)
    assert pred_ee18.shape == (B, 50, 18)

    gt_tac = torch.rand(B, 50, 10) * (torch.rand(B, 50, 10) > 0.6).float()
    gt_ee18 = torch.randn(B, 50, 18)
    losses = compute_stage1_rlt_loss(pred_tac, gt_tac, pred_ee18, gt_ee18)
    losses["loss"].backward()

    assert enc.rl_query.grad is not None and float(enc.rl_query.grad.abs().sum()) > 0.0
    assert enc.body_proj[1].weight.grad is not None and float(enc.body_proj[1].weight.grad.abs().sum()) > 0.0
    assert enc.prefix_proj[1].weight.grad is not None and float(enc.prefix_proj[1].weight.grad.abs().sum()) > 0.0


def test_stage2_28d_sensor_window_causal_cnn_and_anchored_ppo():
    src_root = Path(__file__).resolve().parents[4]
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))
    from isaac_sim4OpenHLM.controllers.tactile_residual_ppo import (
        AnchoredPPOTrainer,
        CausalTactile1DCNN,
        RolloutBuffer,
        TactileNormalizer as S2Norm,
        TactileResidualActorCritic18D,
        TactileSensorWindow28D,
    )

    # 1. Pure 28-D sensor window [F_tilde(10), q_hand(12), q_wrist(6)]
    win = TactileSensorWindow28D(S2Norm(f_noise=0.05, f0=0.5, f_q95=10.0), window_len=16)
    buf0 = win.reset(np.zeros(10), np.full(12, 0.2), np.full(6, 0.1))
    assert buf0.shape == (16, 28)
    assert np.all(buf0[:, :10] == 0.0)
    buf1 = win.push(np.full(10, 5.0), np.full(12, 0.5), np.full(6, -0.2))
    assert float(buf1[-1, 0]) > 0.5 and float(buf1[-2, 0]) == 0.0

    # 2. Strict temporal causality of CausalTactile1DCNN: changing future frames MUST NOT alter earlier outputs
    torch.manual_seed(7)
    cnn = CausalTactile1DCNN(in_dim=28, hidden_dim=128).eval()
    x1 = torch.randn(2, 16, 28)
    x2 = x1.clone()
    x2[:, 10:, :] += 5.0  # Perturb future frames [10..15]
    with torch.no_grad():
        y1 = cnn.forward_sequence(x1)
        y2 = cnn.forward_sequence(x2)
    torch.testing.assert_close(y1[:, :10, :], y2[:, :10, :], atol=1e-6, rtol=1e-6)
    assert float((y1[:, 10:, :] - y2[:, 10:, :]).abs().max()) > 1e-3

    # 3. Actor-Critic 18-D: ablate_zero_rlt ignores e_rl completely, non-ablate responds to e_rl
    pol_full = TactileResidualActorCritic18D(ablate_zero_rlt=False, p_ref_drop=0.30).eval()
    pol_abl = TactileResidualActorCritic18D(ablate_zero_rlt=True, p_ref_drop=0.30).eval()
    pol_abl.load_state_dict(pol_full.state_dict())

    e1 = torch.randn(4, 64)
    e2 = torch.randn(4, 64)
    aref = torch.rand(4, 18)
    with torch.no_grad():
        m_a1 = pol_abl.forward_actor_mean(e1, x1.repeat(2, 1, 1), aref)
        m_a2 = pol_abl.forward_actor_mean(e2, x1.repeat(2, 1, 1), aref)
        torch.testing.assert_close(m_a1, m_a2, atol=1e-6, rtol=1e-6)

        m_f1 = pol_full.forward_actor_mean(e1, x1.repeat(2, 1, 1), aref)
        m_f2 = pol_full.forward_actor_mean(e2, x1.repeat(2, 1, 1), aref)
        assert float((m_f1 - m_f2).abs().max()) > 1e-5

    # 4. AnchoredPPOTrainer update with Reference Action Dropout succeeds with finite stats & gradients
    trainer = AnchoredPPOTrainer(pol_full, lr=5e-5, ppo_epochs=2, minibatch_size=12, device="cpu")
    rb = RolloutBuffer()
    for t in range(12):
        e_np = np.random.randn(64).astype(np.float32)
        w_np = np.random.randn(16, 28).astype(np.float32)
        ar_np = np.random.rand(18).astype(np.float32)
        with torch.no_grad():
            a_t, lp_t, v_t, _, dm_t = pol_full.act(
                torch.from_numpy(e_np)[None],
                torch.from_numpy(w_np)[None],
                torch.from_numpy(ar_np)[None],
                apply_ref_dropout=True,
            )
        rb.add(e_np, w_np, ar_np, a_t[0].numpy(), float(lp_t[0]), float(v_t[0]), 0.5 if t == 11 else 0.0, t == 11, bool(dm_t[0, 0]))
    stats = trainer.update(rb)
    assert np.isfinite(stats["loss_total"]) and stats["loss_anchor"] >= 0.0
    assert stats["approx_kl"] < 0.25, f"Unexpected KL explosion: {stats}"
    assert float((m_f1 - aref).norm(dim=-1).mean()) < 0.10, "Initial policy drifted too far from Base VLA prior"
