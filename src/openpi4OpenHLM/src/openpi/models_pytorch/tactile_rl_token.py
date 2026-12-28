"""Whole-Body-Aware Tactile RL Token Encoder-Decoder & Non-Intrusive VLA Feature Extraction.

Stage 1 (Offline Physics-Supervised Bottleneck):
  - Inputs from frozen `PI0DualExpertPytorch` (`pi05=True`):
      1. `prefix_out`: top-layer VLM Prefix hidden states (3 camera views 2x2-pooled to 192 tokens
         + all valid language & pi0.5 discrete 34-D whole-body state tokens), dim=2048.
      2. `body_out`: final-denoising-step Body Expert full whole-body 34-D motion plan hidden
         states `[B, 50, 1024]` (stepping, waist, shoulders, elbows, wrists).
      3. `hand_out`: final-denoising-step Hand Expert hidden states `[B, 51, 1024]`
         (1 current 12-D hand state token + 50 future 12-D hand action tokens).
  - Encoder (~2.4M params, retained at inference):
      Single learnable query `q_rl` attends over the whole-body context via 2-layer Pre-LN
      Cross-Attention -> outputs compact 64-D contact-intent token `e_rl`.
  - Decoder (Stage-1 training only, discarded afterwards):
      Reconstructs future 50-step processed 10-D fingertip tactile forces `F_tilde` and future
      50-step 18-D end-effector motion (`[hand_12, wrist_6]`) from `e_rl` alone.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

# Canonical Dual-Expert 46-D <-> 18-D end-effector index contracts:
# 6-D dual wrist canonical order: [L_roll, L_pitch, L_yaw, R_roll, R_pitch, R_yaw]
WRIST_DUAL46_IDX_6: tuple[int, ...] = (4, 5, 6, 12, 13, 14)
HAND_DUAL46_SLICE: slice = slice(34, 46)
# 29-D MuJoCo / HW body order -> 6-D wrist indices
WRIST_HW_IDX_6: tuple[int, ...] = (19, 20, 21, 26, 27, 28)
# 29-D IsaacLab interleaved body order corresponding to WRIST_HW_IDX_6
WRIST_HW6_TO_ISAACLAB_IDX: tuple[int, ...] = (23, 25, 27, 24, 26, 28)


def extract_ee18_from_dual46(arr_46: np.ndarray | Tensor) -> np.ndarray | Tensor:
    """Extract canonical 18-D end-effector vector `[hand_12, wrist_6]` from Dual-Expert 46-D array/tensor."""
    if isinstance(arr_46, torch.Tensor):
        hand_12 = arr_46[..., HAND_DUAL46_SLICE]
        wrist_6 = arr_46[..., list(WRIST_DUAL46_IDX_6)]
        return torch.cat([hand_12, wrist_6], dim=-1)
    arr = np.asarray(arr_46, dtype=np.float32)
    hand_12 = arr[..., HAND_DUAL46_SLICE]
    wrist_6 = arr[..., list(WRIST_DUAL46_IDX_6)]
    return np.concatenate([hand_12, wrist_6], axis=-1)


@dataclasses.dataclass
class TactileNormalizer:
    """Unified 10-D fingertip tactile deadzone + log-quantile normalizer into `[0.0, 1.0]`.

    F_clean = max(0, F_raw - f_noise)
    F_tilde = clip(log(1 + F_clean / f0) / log(1 + f_q95 / f0), 0.0, 1.0)
    Non-contact readings (<= f_noise) map strictly to exact 0.0.
    """

    f_noise: float = 0.05
    f0: float = 0.50
    f_q95: float = 5.00

    @property
    def _denom(self) -> float:
        return math.log1p(max(float(self.f_q95), 0.5) / max(float(self.f0), 1e-4))

    def normalize_np(self, f_raw: np.ndarray) -> np.ndarray:
        f = np.asarray(f_raw, dtype=np.float32)
        f_clean = np.maximum(0.0, f - float(self.f_noise))
        f_tilde = np.log1p(f_clean / float(self.f0)) / self._denom
        return np.clip(f_tilde, 0.0, 1.0).astype(np.float32)

    def normalize_torch(self, f_raw: Tensor) -> Tensor:
        f_clean = torch.clamp(f_raw.float() - float(self.f_noise), min=0.0)
        f_tilde = torch.log1p(f_clean / float(self.f0)) / self._denom
        return torch.clamp(f_tilde, 0.0, 1.0)

    @classmethod
    def fit_from_arrays(
        cls,
        tactile_arrays: list[np.ndarray],
        *,
        f_noise: float = 0.05,
        f0: float = 0.50,
        quantile: float = 0.95,
        min_q95: float = 1.0,
    ) -> TactileNormalizer:
        contact_vals = []
        for arr in tactile_arrays:
            a = np.asarray(arr, dtype=np.float32).reshape(-1)
            active = a[a > f_noise] - f_noise
            if active.size > 0:
                contact_vals.append(active)
        if not contact_vals:
            f_q95 = 5.0
        else:
            all_active = np.concatenate(contact_vals, axis=0)
            f_q95 = max(float(np.quantile(all_active, quantile)), float(min_q95))
        return cls(f_noise=float(f_noise), f0=float(f0), f_q95=float(f_q95))

    def to_dict(self) -> dict[str, float]:
        return {"f_noise": float(self.f_noise), "f0": float(self.f0), "f_q95": float(self.f_q95)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TactileNormalizer:
        return cls(
            f_noise=float(data.get("f_noise", 0.05)),
            f0=float(data.get("f0", 0.50)),
            f_q95=float(data.get("f_q95", 5.0)),
        )

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> TactileNormalizer:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def pool_vlm_prefix_wholebody(
    prefix_out: Tensor,
    prefix_pad_masks: Tensor,
    *,
    num_cameras: int = 3,
    grid_hw: int = 16,
    trim_trailing_pad: bool = False,
) -> tuple[Tensor, Tensor]:
    """Deterministically 2x2 average-pool the 3 camera visual grids (768 -> 192 tokens) while keeping
    100% of language & pi0.5 discrete 34-D whole-body state tokens untouched.

    Args:
        prefix_out: `[B, L_pref, D_vlm]` top-layer VLM prefix hidden states.
        prefix_pad_masks: `[B, L_pref]` bool mask (`True` = valid token, `False` = pad).
    Returns:
        `(prefix_compact [B, 192 + L_lang', D_vlm], compact_pad_mask [B, 192 + L_lang'])`.
    """
    bsize, seq_len, dim = prefix_out.shape
    num_vis = num_cameras * grid_hw * grid_hw
    if seq_len < num_vis:
        raise ValueError(f"Expected prefix length >= {num_vis}, got {seq_len}")

    vis = prefix_out[:, :num_vis, :].reshape(bsize, num_cameras, grid_hw, grid_hw, dim)
    # 2x2 average pooling over spatial (H, W) -> [B, num_cameras, 8, 8, D] -> [B, 192, D]
    vis_pooled = (
        vis.permute(0, 1, 4, 2, 3)
        .reshape(bsize * num_cameras, dim, grid_hw, grid_hw)
    )
    vis_pooled = F.avg_pool2d(vis_pooled, kernel_size=2, stride=2)
    ph = grid_hw // 2
    vis_pooled = (
        vis_pooled.reshape(bsize, num_cameras, dim, ph, ph)
        .permute(0, 1, 3, 4, 2)
        .reshape(bsize, num_cameras * ph * ph, dim)
    )

    vis_mask = prefix_pad_masks[:, :num_vis].bool().reshape(bsize, num_cameras, ph, 2, ph, 2).any(dim=(3, 5))
    vis_mask = vis_mask.reshape(bsize, num_cameras * ph * ph)

    lang_state = prefix_out[:, num_vis:, :]
    lang_mask = prefix_pad_masks[:, num_vis:].bool()
    if trim_trailing_pad and lang_mask.shape[1] > 0:
        valid_any = lang_mask.any(dim=0)
        if valid_any.any():
            last_valid = int(torch.nonzero(valid_any, as_tuple=False)[-1].item()) + 1
        else:
            last_valid = 1
        lang_state = lang_state[:, :last_valid, :]
        lang_mask = lang_mask[:, :last_valid]

    compact = torch.cat([vis_pooled, lang_state], dim=1)
    compact_mask = torch.cat([vis_mask, lang_mask], dim=1)
    return compact, compact_mask


class _CrossAttentionBlock(nn.Module):
    """Pre-LN Multi-Head Cross-Attention + Pre-LN SwiGLU/GELU FFN."""

    def __init__(self, d_model: int = 256, nhead: int = 8, ffn_dim: int = 1024, dropout: float = 0.05):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, query: Tensor, context: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        q_n = self.norm_q(query)
        kv_n = self.norm_kv(context)
        attn_out, _ = self.attn(q_n, kv_n, kv_n, key_padding_mask=key_padding_mask, need_weights=False)
        x = query + attn_out
        x = x + self.ffn(self.norm_ffn(x))
        return x


class RLTokenEncoder(nn.Module):
    """Compresses frozen whole-body VLA latents into a compact 64-D contact-intent `RL Token`.

    Inputs:
      - `prefix_compact`: `[B, L_p, 2048]` (2x2-pooled 3-cam visual tokens + language + 34-D discrete body state)
      - `prefix_pad_mask`: `[B, L_p]` bool (`True` = valid token)
      - `body_out`: `[B, 50, 1024]` (final denoising step full whole-body 34-D action hidden states)
      - `hand_out`: `[B, 51, 1024]` (final denoising step 1 hand-state token + 50 hand-action hidden states)
    Output:
      - `e_rl`: `[B, 64]` bounded in `[-1, 1]` via LayerNorm + Tanh.
    """

    def __init__(
        self,
        *,
        vlm_dim: int = 2048,
        body_dim: int = 1024,
        hand_dim: int = 1024,
        d_model: int = 256,
        rlt_dim: int = 64,
        num_layers: int = 2,
        nhead: int = 8,
        body_len: int = 50,
        hand_len: int = 51,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.config = {
            "vlm_dim": vlm_dim,
            "body_dim": body_dim,
            "hand_dim": hand_dim,
            "d_model": d_model,
            "rlt_dim": rlt_dim,
            "num_layers": num_layers,
            "nhead": nhead,
            "body_len": body_len,
            "hand_len": hand_len,
            "dropout": dropout,
        }
        self.prefix_proj = nn.Sequential(nn.LayerNorm(vlm_dim), nn.Linear(vlm_dim, d_model))
        self.body_proj = nn.Sequential(nn.LayerNorm(body_dim), nn.Linear(body_dim, d_model))
        self.hand_proj = nn.Sequential(nn.LayerNorm(hand_dim), nn.Linear(hand_dim, d_model))

        # Segment embeddings distinguishing VLM/body-state prefix, Body Expert, and Hand Expert
        self.seg_emb = nn.Parameter(torch.randn(3, 1, d_model) * 0.02)
        self.body_pos_emb = nn.Parameter(torch.randn(1, body_len, d_model) * 0.02)
        self.hand_pos_emb = nn.Parameter(torch.randn(1, hand_len, d_model) * 0.02)

        self.rl_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.layers = nn.ModuleList(
            [_CrossAttentionBlock(d_model=d_model, nhead=nhead, ffn_dim=d_model * 4, dropout=dropout) for _ in range(num_layers)]
        )
        self.out_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, rlt_dim),
            nn.LayerNorm(rlt_dim),
            nn.Tanh(),
        )

    def forward(
        self,
        prefix_compact: Tensor,
        prefix_pad_mask: Tensor,
        body_out: Tensor,
        hand_out: Tensor,
    ) -> Tensor:
        bsize = prefix_compact.shape[0]
        device = prefix_compact.device

        p_tok = self.prefix_proj(prefix_compact.float()) + self.seg_emb[0]
        b_tok = self.body_proj(body_out.float()) + self.seg_emb[1] + self.body_pos_emb[:, : body_out.shape[1], :]
        h_tok = self.hand_proj(hand_out.float()) + self.seg_emb[2] + self.hand_pos_emb[:, : hand_out.shape[1], :]

        context = torch.cat([p_tok, b_tok, h_tok], dim=1)

        # key_padding_mask uses True = IGNORE/PAD per PyTorch MultiheadAttention convention
        p_ignore = ~prefix_pad_mask.bool()
        bh_valid = torch.zeros((bsize, b_tok.shape[1] + h_tok.shape[1]), dtype=torch.bool, device=device)
        key_padding_mask = torch.cat([p_ignore, bh_valid], dim=1)

        q = self.rl_query.expand(bsize, -1, -1)
        for layer in self.layers:
            q = layer(q, context, key_padding_mask=key_padding_mask)

        return self.out_head(q[:, 0, :])


class RLTokenFutureDecoder(nn.Module):
    """Stage-1 physics-supervised bottleneck decoder (discarded after Stage 1).

    Reconstructs future `horizon=50` steps of:
      - 10-D normalized fingertip tactile forces `F_tilde` in `[0, 1]`
      - 18-D end-effector motion `[hand_12, wrist_6]`
    purely from the 64-D `RL Token` `e_rl`.
    """

    def __init__(
        self,
        *,
        rlt_dim: int = 64,
        d_model: int = 256,
        horizon: int = 50,
        tactile_dim: int = 10,
        ee_dim: int = 18,
        num_layers: int = 2,
        nhead: int = 8,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.horizon = horizon
        self.rlt_to_d = nn.Sequential(nn.Linear(rlt_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.step_pos = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.tactile_head = nn.Linear(d_model, tactile_dim)
        self.ee18_head = nn.Linear(d_model, ee_dim)

    def forward(self, e_rl: Tensor) -> tuple[Tensor, Tensor]:
        bsize = e_rl.shape[0]
        base = self.rlt_to_d(e_rl)[:, None, :].expand(bsize, self.horizon, -1)
        h = self.temporal(base + self.step_pos)
        h = self.norm(h)
        pred_tactile = torch.sigmoid(self.tactile_head(h))
        pred_ee18 = self.ee18_head(h)
        return pred_tactile, pred_ee18


def compute_stage1_rlt_loss(
    pred_tactile: Tensor,
    gt_tactile: Tensor,
    pred_ee18: Tensor,
    gt_ee18: Tensor,
    step_valid_mask: Tensor | None = None,
    *,
    contact_boost: float = 3.0,
    ee18_weight: float = 0.5,
) -> dict[str, Tensor]:
    """Compute Stage-1 contact-weighted tactile + 18-D end-effector reconstruction loss."""
    bsize, horizon, _ = pred_tactile.shape
    if step_valid_mask is None:
        vmask = torch.ones((bsize, horizon, 1), dtype=torch.float32, device=pred_tactile.device)
    else:
        vmask = step_valid_mask.float()
        if vmask.ndim == 2:
            vmask = vmask[:, :, None]

    w_tac = (1.0 + float(contact_boost) * (gt_tactile > 0.0).float()) * vmask
    err_tac = F.smooth_l1_loss(pred_tactile, gt_tactile, reduction="none", beta=0.05)
    loss_tac = (err_tac * w_tac).sum() / w_tac.sum().clamp_min(1.0)

    err_ee18 = F.smooth_l1_loss(pred_ee18, gt_ee18, reduction="none", beta=0.05) * vmask
    loss_ee18 = err_ee18.sum() / (vmask.sum() * float(pred_ee18.shape[-1])).clamp_min(1.0)

    total = loss_tac + float(ee18_weight) * loss_ee18

    with torch.no_grad():
        mae_tac = ((pred_tactile - gt_tactile).abs() * vmask).sum() / (vmask.sum() * float(pred_tactile.shape[-1])).clamp_min(1.0)
        contact_mask = (gt_tactile > 0.0).float() * vmask
        mae_tac_contact = ((pred_tactile - gt_tactile).abs() * contact_mask).sum() / contact_mask.sum().clamp_min(1.0)
        mae_ee18 = ((pred_ee18 - gt_ee18).abs() * vmask).sum() / (vmask.sum() * float(pred_ee18.shape[-1])).clamp_min(1.0)

    return {
        "loss": total,
        "loss_tactile": loss_tac,
        "loss_ee18": loss_ee18,
        "mae_tactile": mae_tac,
        "mae_tactile_contact": mae_tac_contact,
        "mae_ee18": mae_ee18,
    }


@torch.no_grad()
def extract_wholebody_vla_latents_and_actions(
    model: Any,
    device: torch.device | str,
    observation: Any,
    *,
    num_steps: int = 10,
    noise: Tensor | None = None,
    trim_trailing_pad: bool = False,
) -> dict[str, Tensor]:
    """Run synchronized 10-step Euler denoising on frozen `PI0DualExpertPytorch` while returning
    both the denoised 46-D action chunk and the whole-body internal representations for `RLTokenEncoder`.

    Zero extra forward passes compared to `model.sample_actions(..., use_kv_cache=True)`.
    """
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    bsize = observation.state.shape[0]
    horizon = model.config.action_horizon
    total_dim = model.body_dim + model.hand_dim

    if noise is None:
        noise = model.sample_noise((bsize, horizon, total_dim), device)

    images, img_masks, lang_tokens, lang_masks, state, _ = model._preprocess_observation(observation, train=False)

    dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
    x_body = noise[..., : model.body_dim]
    x_hand = noise[..., model.body_dim : total_dim]

    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    target_dtype = model.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
    if target_dtype == torch.bfloat16:
        prefix_embs = prefix_embs.to(torch.bfloat16)

    prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_4d = model._prepare_attention_masks_4d(prefix_att_2d)

    prefix_out, past_key_values = model.paligemma_with_expert.forward_prefix_cache(
        prefix_embeds=prefix_embs,
        attention_mask=prefix_att_4d,
        position_ids=prefix_pos_ids,
    )

    last_body_out: Tensor | None = None
    last_hand_out: Tensor | None = None

    t_val = torch.tensor(1.0, dtype=torch.float32, device=device)
    while t_val >= -dt / 2:
        timestep = t_val.expand(bsize)
        body_embs, body_pad, body_att, body_adarms = model.embed_body_suffix(x_body, timestep)
        hand_embs, hand_pad, hand_att, hand_adarms = model.embed_hand_suffix(state, x_hand, timestep)
        if target_dtype == torch.bfloat16:
            body_embs = body_embs.to(torch.bfloat16)
            hand_embs = hand_embs.to(torch.bfloat16)

        suffix_pad = torch.cat([body_pad, hand_pad], dim=1)
        suffix_att = torch.cat([body_att, hand_att], dim=1)
        prefix_len = prefix_pad_masks.shape[1]
        suffix_len = suffix_pad.shape[1]

        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(bsize, suffix_len, prefix_len)
        suffix_att_2d = make_att_2d_masks(suffix_pad, suffix_att)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
        full_att_4d = model._prepare_attention_masks_4d(full_att_2d)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        suffix_pos_ids = prefix_offsets + torch.cumsum(suffix_pad, dim=1) - 1

        body_out, hand_out = model.paligemma_with_expert.forward_suffix_cached(
            prefix_past_key_values=past_key_values,
            suffix_embeds=[body_embs, hand_embs],
            suffix_attention_mask=full_att_4d,
            suffix_position_ids=suffix_pos_ids,
            suffix_adarms_cond=[body_adarms, hand_adarms],
        )
        last_body_out = body_out  # [B, 50, 1024]
        last_hand_out = hand_out  # [B, 51, 1024]

        net_body = model.action_out_proj(body_out[:, -horizon:].to(torch.float32))
        net_hand = model.hand_action_out_proj(hand_out[:, -horizon:].to(torch.float32))
        if model.config.x_pred:
            t_exp = timestep[:, None, None].clamp_min(0.05)
            v_b = (x_body - net_body) / t_exp
            v_h = (x_hand - net_hand) / t_exp
        else:
            v_b, v_h = net_body, net_hand

        x_body = x_body + dt * v_b
        x_hand = x_hand + dt * v_h
        t_val = t_val + dt

    assert last_body_out is not None and last_hand_out is not None
    prefix_compact, prefix_compact_mask = pool_vlm_prefix_wholebody(
        prefix_out, prefix_pad_masks, trim_trailing_pad=trim_trailing_pad
    )
    return {
        "actions": torch.cat([x_body, x_hand], dim=-1),
        "prefix_compact": prefix_compact,
        "prefix_pad_mask": prefix_compact_mask,
        "body_out": last_body_out,
        "hand_out": last_hand_out,
    }


def load_rlt_encoder_checkpoint(ckpt_path: str | Path, device: torch.device | str = "cuda") -> tuple[RLTokenEncoder, dict[str, Any]]:
    """Load saved Stage-1 `RLTokenEncoder` weights and metadata."""
    payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = payload["encoder_config"]
    encoder = RLTokenEncoder(**cfg).to(device)
    encoder.load_state_dict(payload["encoder_state_dict"], strict=True)
    encoder.eval()
    return encoder, payload


class PolicyWithRLToken:
    """Drop-in wrapper around PyTorch `openpi.policies.policy.Policy` that attaches `rl_token (64,)`
    to every `infer()` response without modifying the frozen base VLA weights."""

    def __init__(self, base_policy: Any, rlt_checkpoint: str | Path):
        if not getattr(base_policy, "_is_pytorch_model", False):
            raise ValueError("PolicyWithRLToken requires a PyTorch OpenPI Policy.")
        self._policy = base_policy
        self._device = base_policy._pytorch_device
        self._rlt_encoder, payload = load_rlt_encoder_checkpoint(rlt_checkpoint, device=self._device)
        self._tactile_calib = payload.get("tactile_calib", {})
        self._metadata = dict(base_policy.metadata)
        self._metadata["rlt_enabled"] = True
        self._metadata["rlt_dim"] = int(self._rlt_encoder.config["rlt_dim"])
        self._metadata["tactile_calib"] = self._tactile_calib

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    @torch.no_grad()
    def infer(self, obs: dict, *, noise: np.ndarray | None = None, **kwargs) -> dict:
        import jax
        from openpi.models import model as _model

        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._policy._input_transform(inputs)
        inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._device)[None, ...], inputs)

        sample_kwargs = dict(self._policy._sample_kwargs)
        if noise is not None:
            noise_t = torch.from_numpy(noise).to(self._device)
            if noise_t.ndim == 2:
                noise_t = noise_t[None, ...]
            sample_kwargs["noise"] = noise_t
        sample_kwargs.update(kwargs)
        num_steps = int(sample_kwargs.get("num_steps", 10))
        noise_arg = sample_kwargs.get("noise", None)

        observation = _model.Observation.from_dict(inputs)
        t0 = time.monotonic()
        res = extract_wholebody_vla_latents_and_actions(
            self._policy._model,
            self._device,
            observation,
            num_steps=num_steps,
            noise=noise_arg,
            trim_trailing_pad=False,
        )
        e_rl = self._rlt_encoder(
            res["prefix_compact"],
            res["prefix_pad_mask"],
            res["body_out"],
            res["hand_out"],
        )
        model_time = time.monotonic() - t0

        outputs = {
            "state": np.asarray(inputs["state"][0].detach().cpu()),
            "actions": np.asarray(res["actions"][0].detach().cpu()),
        }
        if "last_action" in inputs:
            outputs["last_action"] = inputs["last_action"][0].detach().cpu().numpy()

        outputs = self._policy._output_transform(outputs)
        outputs["rl_token"] = np.asarray(e_rl[0].detach().float().cpu(), dtype=np.float32)
        outputs["policy_timing"] = {"infer_ms": model_time * 1000.0}
        return outputs
