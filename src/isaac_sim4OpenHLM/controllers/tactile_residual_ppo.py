"""Stage-2 Minimalist 28-D Pure-Sensor Causal 1D-CNN + 18-D Tactile Residual Anchored PPO.

Strictly aligned with the finalized architecture:
  1. Pure objective 50 Hz sensor sliding window (`16 x 28D`):
       x_tac = [F_tilde(10), q_hand_norm(12), q_wrist_rad(6)]
     Contains ZERO previous commands and ZERO tracking errors, eliminating overlap with
     `a_ref_18` and preventing any `q + e = a_{t-1}` shortcut during Reference Action Dropout.
  2. 3-layer strictly causal 1D-CNN (`28 -> 64 -> 128 -> 128`, left-padded) -> `h_tac (128D)`.
  3. 3-layer Actor-Critic MLP taking ONLY 3 orthogonal inputs (`210D`):
       [e_rl(64), h_tac(128), a_ref_18(18)] -> directly outputs 18-D refined target action mean
       `mu_theta(s)` (`[hand_12, wrist_6]`), with `p_ref_drop=0.30` Reference Action Dropout,
       RLT anchor regularization `lambda * ||mu_theta - a_ref_18||_W^2`, and ZERO extra hard
       policy-level safety locks (physical range & velocity limits are enforced natively by
       downstream `Revo2DirectHandDriver` and `SonicWholeBodyController`).
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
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


@dataclasses.dataclass
class TactileNormalizer:
    """Unified 10-D fingertip tactile deadzone + log-quantile normalizer into `[0.0, 1.0]`."""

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

    def to_dict(self) -> dict[str, float]:
        return {"f_noise": float(self.f_noise), "f0": float(self.f0), "f_q95": float(self.f_q95)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TactileNormalizer:
        return cls(
            f_noise=float(data.get("f_noise", 0.05)),
            f0=float(data.get("f0", 0.50)),
            f_q95=float(data.get("f_q95", 5.0)),
        )

    @classmethod
    def load_json(cls, path: str | Path) -> TactileNormalizer:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class TactileSensorWindow28D:
    """Rolling `K x 28D` (default 16 frames @ 50 Hz = 0.32 s) pure objective sensor window:
    `[F_tilde(10), q_hand_norm(12), q_wrist_rad(6)]`."""

    def __init__(self, normalizer: TactileNormalizer, window_len: int = 16):
        self.normalizer = normalizer
        self.window_len = int(window_len)
        self._buf = np.zeros((self.window_len, 28), dtype=np.float32)
        self._initialized = False

    def _pack_frame(self, f_raw_10: np.ndarray, q_hand_norm_12: np.ndarray, q_wrist_rad_6: np.ndarray) -> np.ndarray:
        f_tilde = self.normalizer.normalize_np(np.asarray(f_raw_10, dtype=np.float32).reshape(10))
        qh = np.asarray(q_hand_norm_12, dtype=np.float32).reshape(12)
        qw = np.asarray(q_wrist_rad_6, dtype=np.float32).reshape(6)
        return np.concatenate([f_tilde, qh, qw], axis=0)

    def reset(self, f_raw_10: np.ndarray, q_hand_norm_12: np.ndarray, q_wrist_rad_6: np.ndarray) -> np.ndarray:
        frame = self._pack_frame(f_raw_10, q_hand_norm_12, q_wrist_rad_6)
        self._buf[:] = frame[None, :]
        self._initialized = True
        return self._buf.copy()

    def push(self, f_raw_10: np.ndarray, q_hand_norm_12: np.ndarray, q_wrist_rad_6: np.ndarray) -> np.ndarray:
        frame = self._pack_frame(f_raw_10, q_hand_norm_12, q_wrist_rad_6)
        if not self._initialized:
            self._buf[:] = frame[None, :]
            self._initialized = True
        else:
            self._buf[:-1] = self._buf[1:]
            self._buf[-1] = frame
        return self._buf.copy()

    def get(self) -> np.ndarray:
        return self._buf.copy()


class _CausalConvBlock(nn.Module):
    """Strictly causal 1D convolution block (left padding only + per-timestep LayerNorm, zero future leakage)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3):
        super().__init__()
        self.pad_left = kernel_size - 1
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=0)
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, C, T]
        y = self.conv(F.pad(x, (self.pad_left, 0)))          # [B, C_out, T]
        y = self.norm(y.transpose(1, 2)).transpose(1, 2)      # normalize strictly per timestep
        return F.silu(y)


class CausalTactile1DCNN(nn.Module):
    """3-layer strictly causal 1D-CNN (`28 -> 64 -> 128 -> 128`) over `K=16` sensor frames."""

    def __init__(self, in_dim: int = 28, hidden_dim: int = 128):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.blocks = nn.Sequential(
            _CausalConvBlock(in_dim, 64, kernel_size=3),
            _CausalConvBlock(64, hidden_dim, kernel_size=3),
            _CausalConvBlock(hidden_dim, hidden_dim, kernel_size=3),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward_sequence(self, tac_window: Tensor) -> Tensor:
        # tac_window: [B, K, 28] -> [B, K, hidden_dim]
        x = tac_window.float().transpose(1, 2)  # [B, 28, K]
        h = self.blocks(x).transpose(1, 2)      # [B, K, hidden_dim]
        return self.out_norm(h)

    def forward(self, tac_window: Tensor) -> Tensor:
        return self.forward_sequence(tac_window)[:, -1, :]


class TactileResidualActorCritic18D(nn.Module):
    """Minimalist 18-D (`12D` hand + `6D` wrist) Tactile Actor-Critic.

    Inputs ONLY 3 orthogonal signals:
      - `e_rl`: `[B, 64]` (zeroed when `ablate_zero_rlt=True`)
      - `tac_window`: `[B, 16, 28]` (`[F_tilde(10), q_hand(12), q_wrist(6)]`)
      - `a_ref_18`: `[B, 18]` (`[a_ref_hand(12), a_ref_wrist(6)]`)

    Actor outputs target action mean `mu_theta(s) = a_ref_in + mlp_out([e_rl, h_tac, a_ref_in])`
    with ZERO artificial hard clipping lock:
      - When `a_ref_in = a_ref_18` (70% train + 100% eval), Episode 1 starts seamlessly at the
        Base VLA prior instead of random flailing, while allowing unconstrained refinement.
      - When `a_ref_in = 0` (30% Reference Action Dropout during training), the MLP must predict
        the full 18-D target action from `e_rl` and `h_tac` alone.
    """

    def __init__(
        self,
        *,
        rlt_dim: int = 64,
        tac_in_dim: int = 28,
        tac_feat_dim: int = 128,
        act_dim: int = 18,
        mlp_hidden: int = 256,
        p_ref_drop: float = 0.30,
        ablate_zero_rlt: bool = False,
        init_hand_std: float = 0.06,
        init_wrist_std: float = 0.035,
    ):
        super().__init__()
        self.config = {
            "rlt_dim": int(rlt_dim),
            "tac_in_dim": int(tac_in_dim),
            "tac_feat_dim": int(tac_feat_dim),
            "act_dim": int(act_dim),
            "mlp_hidden": int(mlp_hidden),
            "p_ref_drop": float(p_ref_drop),
            "ablate_zero_rlt": bool(ablate_zero_rlt),
            "init_hand_std": float(init_hand_std),
            "init_wrist_std": float(init_wrist_std),
        }
        self.rlt_dim = int(rlt_dim)
        self.act_dim = int(act_dim)
        self.p_ref_drop = float(p_ref_drop)
        self.ablate_zero_rlt = bool(ablate_zero_rlt)

        self.tac_encoder = CausalTactile1DCNN(in_dim=tac_in_dim, hidden_dim=tac_feat_dim)
        in_mlp = rlt_dim + tac_feat_dim + act_dim  # 64 + 128 + 18 = 210

        self.actor_mlp = nn.Sequential(
            nn.Linear(in_mlp, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, act_dim),
        )
        # Gentle near-prior initialization of final actor layer (NOT zero-locked; full gradient flows)
        nn.init.normal_(self.actor_mlp[-1].weight, mean=0.0, std=0.01)
        self.residual_scale = 0.1  # Unconstrained output conditioning (zero hard clip)
        nn.init.zeros_(self.actor_mlp[-1].bias)

        self.critic_mlp = nn.Sequential(
            nn.Linear(in_mlp, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, 1),
        )

        init_std = torch.tensor([init_hand_std] * 12 + [init_wrist_std] * 6, dtype=torch.float32)
        self.log_std = nn.Parameter(torch.log(init_std))

    def _effective_rlt(self, e_rl: Tensor) -> Tensor:
        if self.ablate_zero_rlt:
            return torch.zeros_like(e_rl.float())
        return e_rl.float()

    def forward_actor_mean(
        self,
        e_rl: Tensor,
        tac_window: Tensor,
        a_ref_18: Tensor,
        *,
        drop_mask: Tensor | None = None,
    ) -> Tensor:
        e_eff = self._effective_rlt(e_rl)
        h_tac = self.tac_encoder(tac_window)
        a_ref_base = a_ref_18.float()
        a_ref_in = a_ref_base
        if drop_mask is not None:
            # Reference Action Dropout zeros a_ref_18 in the MLP input ONLY while preserving
            # the residual prior anchor `a_ref_18 + delta_theta(...)` so dropped/undropped paths
            # share the exact same zero-residual prior without causing anchor/KL conflict.
            a_ref_in = torch.where(drop_mask, torch.zeros_like(a_ref_base), a_ref_base)
        inp = torch.cat([e_eff, h_tac, a_ref_in], dim=-1)
        return a_ref_base + self.residual_scale * self.actor_mlp(inp)

    def forward_value(self, e_rl: Tensor, tac_window: Tensor, a_ref_18: Tensor) -> Tensor:
        e_eff = self._effective_rlt(e_rl)
        h_tac = self.tac_encoder(tac_window)
        inp = torch.cat([e_eff, h_tac, a_ref_18.float()], dim=-1)
        return self.critic_mlp(inp).squeeze(-1)

    def get_std(self) -> Tensor:
        return torch.exp(torch.clamp(self.log_std, min=-4.5, max=-1.0))

    def act(
        self,
        e_rl: Tensor,
        tac_window: Tensor,
        a_ref_18: Tensor,
        *,
        deterministic: bool = False,
        apply_ref_dropout: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Sample or evaluate 18-D action.
        Returns `(action_18, log_prob, value, mu, drop_mask_bool [B, 1])`.
        """
        bsize = e_rl.shape[0]
        if apply_ref_dropout and self.p_ref_drop > 0.0:
            drop_mask = (torch.rand((bsize, 1), device=e_rl.device) < self.p_ref_drop)
        else:
            drop_mask = torch.zeros((bsize, 1), dtype=torch.bool, device=e_rl.device)

        mu = self.forward_actor_mean(e_rl, tac_window, a_ref_18, drop_mask=drop_mask)
        val = self.forward_value(e_rl, tac_window, a_ref_18)
        std = self.get_std().expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        if deterministic:
            action = mu
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, val, mu, drop_mask

    def evaluate_actions(
        self,
        e_rl: Tensor,
        tac_window: Tensor,
        a_ref_18: Tensor,
        actions: Tensor,
        drop_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mu = self.forward_actor_mean(e_rl, tac_window, a_ref_18, drop_mask=drop_mask)
        val = self.forward_value(e_rl, tac_window, a_ref_18)
        std = self.get_std().expand_as(mu)
        dist = torch.distributions.Normal(mu, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, val, mu


class RolloutBuffer:
    """On-policy trajectory buffer with GAE-lambda return computation."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.e_rl: list[np.ndarray] = []
        self.tac_win: list[np.ndarray] = []
        self.a_ref: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.log_probs: list[float] = []
        self.values: list[float] = []
        self.rewards: list[float] = []
        self.dones: list[bool] = []
        self.drop_masks: list[bool] = []

    def add(
        self,
        e_rl: np.ndarray,
        tac_win: np.ndarray,
        a_ref: np.ndarray,
        action: np.ndarray,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
        dropped: bool,
    ) -> None:
        self.e_rl.append(np.asarray(e_rl, dtype=np.float32))
        self.tac_win.append(np.asarray(tac_win, dtype=np.float32))
        self.a_ref.append(np.asarray(a_ref, dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.log_probs.append(float(log_prob))
        self.values.append(float(value))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.drop_masks.append(bool(dropped))

    def __len__(self) -> int:
        return len(self.rewards)

    def compute_gae(self, gamma: float = 0.99, gae_lambda: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.rewards)
        adv = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            non_term = 0.0 if self.dones[t] else 1.0
            next_val = 0.0 if (t == n - 1 or self.dones[t]) else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * non_term - self.values[t]
            last_gae = delta + gamma * gae_lambda * non_term * last_gae
            adv[t] = last_gae
        returns = adv + np.asarray(self.values, dtype=np.float32)
        return adv, returns


class AnchoredPPOTrainer:
    """PPO + RLT Prior Anchoring trainer with Reference Action Dropout.

    L_total = L_ppo_clip + 0.5 * L_vf - ent_coef * H(pi) + anchor_coef * ||mu_theta - a_ref_18||_W^2
    """

    def __init__(
        self,
        policy: TactileResidualActorCritic18D,
        *,
        lr: float = 5e-5,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.005,
        anchor_coef: float = 0.25,
        ppo_epochs: int = 4,
        minibatch_size: int = 64,
        max_grad_norm: float = 0.5,
        target_kl: float = 0.08,
        device: str = "cuda",
    ):
        self.policy = policy.to(device)
        self.device = device
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_eps = float(clip_eps)
        self.vf_coef = float(vf_coef)
        self.ent_coef = float(ent_coef)
        self.anchor_coef = float(anchor_coef)
        self.ppo_epochs = int(ppo_epochs)
        self.minibatch_size = int(minibatch_size)
        self.max_grad_norm = float(max_grad_norm)
        self.target_kl = float(target_kl)

        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=lr, weight_decay=1e-4)
        # Weight matrix W balancing [0,1] finger scale (1.0) and radian wrist scale (2.0)
        self.anchor_weights = torch.tensor([1.0] * 12 + [2.0] * 6, dtype=torch.float32, device=device)

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        n = len(buffer)
        if n == 0:
            return {}

        adv_np, ret_np = buffer.compute_gae(gamma=self.gamma, gae_lambda=self.gae_lambda)
        adv_std = float(np.std(adv_np))
        if adv_std > 1e-6:
            adv_np = (adv_np - float(np.mean(adv_np))) / (adv_std + 1e-8)

        e_rl_t = torch.from_numpy(np.stack(buffer.e_rl, axis=0)).to(self.device)
        tac_t = torch.from_numpy(np.stack(buffer.tac_win, axis=0)).to(self.device)
        aref_t = torch.from_numpy(np.stack(buffer.a_ref, axis=0)).to(self.device)
        act_t = torch.from_numpy(np.stack(buffer.actions, axis=0)).to(self.device)
        old_lp_t = torch.tensor(buffer.log_probs, dtype=torch.float32, device=self.device)
        adv_t = torch.from_numpy(adv_np).to(self.device)
        ret_t = torch.from_numpy(ret_np).to(self.device)
        drop_t = torch.tensor(buffer.drop_masks, dtype=torch.bool, device=self.device)[:, None]

        self.policy.train()
        stats = {
            "loss_total": 0.0,
            "loss_ppo": 0.0,
            "loss_vf": 0.0,
            "loss_anchor": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "mean_std_hand": 0.0,
            "mean_std_wrist": 0.0,
        }
        steps = 0

        for _ in range(self.ppo_epochs):
            ep_kl_sum = 0.0
            ep_steps = 0
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, self.minibatch_size):
                idx = perm[start : start + self.minibatch_size]
                if idx.numel() < 2:
                    continue

                # Evaluate PPO ratio on the exact rollout drop_mask for unbiased importance sampling
                new_lp, ent, val, mu_rollout = self.policy.evaluate_actions(
                    e_rl_t[idx], tac_t[idx], aref_t[idx], act_t[idx], drop_mask=drop_t[idx]
                )
                log_ratio = new_lp - old_lp_t[idx]
                ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t[idx]
                loss_ppo = -torch.min(surr1, surr2).mean()
                loss_vf = F.mse_loss(val, ret_t[idx])

                # RLT anchor regularization with fresh Reference Action Dropout (p_ref_drop)
                fresh_drop = (torch.rand((idx.numel(), 1), device=self.device) < self.policy.p_ref_drop)
                mu_anchor = self.policy.forward_actor_mean(e_rl_t[idx], tac_t[idx], aref_t[idx], drop_mask=fresh_drop)
                diff_sq = (mu_anchor - aref_t[idx]).pow(2) * self.anchor_weights[None, :]
                loss_anchor = diff_sq.mean()

                loss = loss_ppo + self.vf_coef * loss_vf - self.ent_coef * ent.mean() + self.anchor_coef * loss_anchor

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    std_now = self.policy.get_std()
                    stats["loss_total"] += float(loss.item())
                    stats["loss_ppo"] += float(loss_ppo.item())
                    stats["loss_vf"] += float(loss_vf.item())
                    stats["loss_anchor"] += float(loss_anchor.item())
                    stats["entropy"] += float(ent.mean().item())
                    stats["approx_kl"] += float(approx_kl.item())
                    stats["mean_std_hand"] += float(std_now[:12].mean().item())
                    stats["mean_std_wrist"] += float(std_now[12:].mean().item())
                    ep_kl_sum += float(approx_kl.item())
                    ep_steps += 1
                steps += 1
            if self.target_kl > 0.0 and ep_steps > 0 and (ep_kl_sum / ep_steps) > 1.5 * self.target_kl:
                break

        if steps > 0:
            for k in stats:
                stats[k] = round(stats[k] / steps, 6)
        return stats


def save_residual_policy_checkpoint(
    path: str | Path,
    policy: TactileResidualActorCritic18D,
    normalizer: TactileNormalizer,
    extra: dict[str, Any] | None = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "policy_config": policy.config,
        "state_dict": policy.state_dict(),
        "tactile_calib": normalizer.to_dict(),
    }
    if extra:
        payload["extra"] = extra
    tmp = p.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(p)


def load_residual_policy_checkpoint(
    path: str | Path,
    *,
    device: str = "cuda",
    override_ablate_zero_rlt: bool | None = None,
) -> tuple[TactileResidualActorCritic18D, TactileNormalizer, dict[str, Any]]:
    payload = torch.load(str(path), map_location=device, weights_only=False)
    cfg = dict(payload["policy_config"])
    if override_ablate_zero_rlt is not None:
        cfg["ablate_zero_rlt"] = bool(override_ablate_zero_rlt)
    policy = TactileResidualActorCritic18D(**cfg).to(device)
    policy.load_state_dict(payload["state_dict"], strict=True)
    policy.eval()
    normalizer = TactileNormalizer.from_dict(payload.get("tactile_calib", {}))
    return policy, normalizer, payload
