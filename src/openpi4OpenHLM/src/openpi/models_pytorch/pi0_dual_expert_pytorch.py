"""Dual-Action-Expert (Body 34D + Hand 12D) Pi0.5 Flow-Matching VLA in PyTorch.

Key properties:
  1. VLM prefix (3 RGB views + prompt + 34-D discrete state) and 34-D Body Expert remain 100%
     weight- and activation-compatible with OpenHLM (`PI0Pytorch`).
  2. Unidirectional block-causal attention (`VLM Prefix <- Body <- Hand State <- Hand Action`):
     - Body Expert never sees Hand tokens -> 0% perturbation to pretrained whole-body priors.
     - Hand Expert attends at every layer to VLM tokens (including palm-facing wrist cameras)
       AND Body Expert's current-denoising-step KV states (including grasp-intent proxies at dims 7 & 15).
  3. 12-D hand proprioception (`state[:, 34:46]`) enters ONLY Hand Expert as 1 continuous token via
     `hand_state_proj`, with an optional zero-initialized residual `tactile_in_proj` for Revo2 10-D tactile forces.
  4. Supports per-sample `action_loss_mask` `[B, 46]` normalized by active elements so Tabletop samples
     (where lower-body/waist/root 18 dims are masked out) never dilute Body gradients.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Literal

import safetensors.torch
import torch
from torch import Tensor, nn
import torch.nn.functional as F  # noqa: N812

import openpi.models.gemma as _gemma
from openpi.models.pi0_dual_config import Pi0DualConfig
from openpi.models_pytorch.gemma_dual_expert_pytorch import PaliGemmaWithBodyHandExpertsModel
from openpi.models_pytorch.pi0_pytorch import create_sinusoidal_pos_embedding, make_att_2d_masks, sample_beta
import openpi.models_pytorch.preprocessing_pytorch as _preprocessing


class PI0DualExpertPytorch(nn.Module):
    def __init__(self, config: Pi0DualConfig):
        super().__init__()
        if not config.pi05:
            raise ValueError("PI0DualExpertPytorch requires pi05=True (adaRMS + discrete 34-D VLM state).")

        self.config = config
        self.pi05 = True
        self.body_dim = config.body_action_dim
        self.hand_dim = config.hand_action_dim
        self.training_compile_enabled = False
        self.inference_compile_enabled = False
        self.gradient_checkpointing_enabled = False

        vlm_cfg = _gemma.get_config(config.paligemma_variant)
        body_cfg = _gemma.get_config(config.action_expert_variant)
        hand_cfg = _gemma.get_config(config.hand_expert_variant)

        self.paligemma_with_expert = PaliGemmaWithBodyHandExpertsModel(
            vlm_cfg,
            body_cfg,
            hand_cfg,
            use_adarms=[False, True, True],
            precision=config.dtype,
        )

        # Body Expert projections (exact names & float32 dtype matching OpenHLM PI0Pytorch)
        self.action_in_proj = nn.Linear(self.body_dim, body_cfg.width)
        self.action_out_proj = nn.Linear(body_cfg.width, self.body_dim)
        self.time_mlp_in = nn.Linear(body_cfg.width, body_cfg.width)
        self.time_mlp_out = nn.Linear(body_cfg.width, body_cfg.width)

        # Hand Expert projections (float32 for high-precision continuous flow matching)
        if config.hand_state_token:
            self.hand_state_proj = nn.Linear(self.hand_dim, hand_cfg.width)
        else:
            self.hand_state_proj = None

        if config.use_tactile_obs:
            self.tactile_in_proj = nn.Linear(config.tactile_dim, hand_cfg.width)
            nn.init.zeros_(self.tactile_in_proj.weight)
            nn.init.zeros_(self.tactile_in_proj.bias)
        else:
            self.tactile_in_proj = None

        self.hand_action_in_proj = nn.Linear(self.hand_dim, hand_cfg.width)
        self.hand_action_out_proj = nn.Linear(hand_cfg.width, self.hand_dim)
        self.hand_time_mlp_in = nn.Linear(hand_cfg.width, hand_cfg.width)
        self.hand_time_mlp_out = nn.Linear(hand_cfg.width, hand_cfg.width)

        self._reset_hand_projections()

        torch.set_float32_matmul_precision("high")

        msg = (
            "transformers_replace is not installed correctly. Please install transformers==4.53.2 and copy "
            "./src/openpi/models_pytorch/transformers_replace/* into site-packages/transformers/."
        )
        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None

    def _reset_hand_projections(self) -> None:
        if self.hand_state_proj is not None:
            nn.init.xavier_uniform_(self.hand_state_proj.weight)
            nn.init.zeros_(self.hand_state_proj.bias)
        nn.init.xavier_uniform_(self.hand_action_in_proj.weight)
        nn.init.zeros_(self.hand_action_in_proj.bias)
        # Small-variance output init so initial hand velocity field starts smooth near zero
        nn.init.normal_(self.hand_action_out_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.hand_action_out_proj.bias)

    def compile_for_training(self) -> None:
        if self.training_compile_enabled:
            return
        self.forward_detailed = torch.compile(self.forward_detailed, mode="default")
        self.training_compile_enabled = True
        logging.info("Enabled torch.compile for PI0DualExpertPytorch.forward_detailed")

    def compile_for_inference(self, mode: str | None = None) -> None:
        """Compile static-shape VLM prefix pass and single-step Dual-Expert denoising (dynamic num_steps & RTC)."""
        if self.inference_compile_enabled:
            return
        if os.environ.get("TORCH_COMPILE_DISABLE", "0") == "1":
            logging.info("TORCH_COMPILE_DISABLE=1; skipping inference torch.compile")
            return
        compile_mode = mode or os.environ.get("OPENPI_INFER_COMPILE_MODE", "reduce-overhead")
        self._compiled_prefix_step = torch.compile(self._compute_prefix_kv_tensors, mode=compile_mode)
        self._compiled_denoise_step = torch.compile(self._denoise_step_tensors, mode=compile_mode)
        self.inference_compile_enabled = True
        logging.info("Enabled torch.compile (mode=%s) for PI0DualExpertPytorch inference (prefix + denoise_step)", compile_mode)

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_hand_expert.model.gradient_checkpointing = True
        logging.info("Enabled gradient checkpointing for PI0DualExpertPytorch")

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.gradient_checkpointing = False
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = False
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_hand_expert.model.gradient_checkpointing = False
        logging.info("Disabled gradient checkpointing for PI0DualExpertPytorch")

    def _apply_checkpoint(self, func, *args, **kwargs):
        if self.gradient_checkpointing_enabled and self.training:
            has_grad_input = any(isinstance(a, Tensor) and a.requires_grad for a in args)
            if has_grad_input:
                return torch.utils.checkpoint.checkpoint(
                    func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
                )
        return func(*args, **kwargs)

    @staticmethod
    def _prepare_attention_masks_4d(att_2d_masks: Tensor) -> Tensor:
        return torch.where(att_2d_masks[:, None, :, :], 0.0, -2.3819763e38)

    def _preprocess_observation(self, observation, *, train: bool = True):
        proc = _preprocessing.preprocess_observation_pytorch(observation, train=train)
        return (
            list(proc.images.values()),
            list(proc.image_masks.values()),
            proc.tokenized_prompt,
            proc.tokenized_prompt_mask,
            proc.state,
            getattr(proc, "action_loss_mask", None),
        )

    @staticmethod
    def sample_noise(shape, device) -> Tensor:
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)

    def sample_time(self, bsize: int, device) -> Tensor:
        if self.config.timestep_distribution == "uniform":
            time = torch.rand(bsize, dtype=torch.float32, device=device)
        elif self.config.timestep_distribution == "shifted_beta":
            time_beta = sample_beta(1.5, 1.0, bsize, device)
            time = time_beta * 0.999 + 0.001
        else:
            raise ValueError(f"Invalid timestep_distribution: {self.config.timestep_distribution}")
        return time.to(dtype=torch.float32, device=device)

    def _vlm_trainable(self) -> bool:
        return any(p.requires_grad for p in self.paligemma_with_expert.paligemma.parameters())

    def _body_trainable(self) -> bool:
        return any(p.requires_grad for p in self.action_in_proj.parameters()) or any(
            p.requires_grad for p in self.paligemma_with_expert.gemma_expert.model.parameters()
        )

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks) -> tuple[Tensor, Tensor, Tensor]:
        embs = []
        pad_masks = []
        att_masks = []

        for img, img_mask in zip(images, img_masks, strict=True):
            img_emb = self.paligemma_with_expert.embed_image(img)
            bsize, num_img_embs = img_emb.shape[:2]
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

        lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        embs_t = torch.cat(embs, dim=1)
        pad_masks_t = torch.cat(pad_masks, dim=1)
        bsize = pad_masks_t.shape[0]
        att_masks_t = torch.tensor(att_masks, dtype=torch.int32, device=pad_masks_t.device)[None, :].expand(
            bsize, len(att_masks)
        )
        return embs_t, pad_masks_t, att_masks_t

    def embed_body_suffix(self, noisy_body_actions: Tensor, timestep: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Embed 34-D noisy body actions + adaRMS time conditioning (100% identical to OpenHLM PI0Pytorch)."""
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        ).type(dtype=timestep.dtype)

        body_emb = self.action_in_proj(noisy_body_actions.to(self.action_in_proj.weight.dtype))
        x = F.silu(self.time_mlp_in(time_emb.to(self.time_mlp_in.weight.dtype)))
        adarms_cond = F.silu(self.time_mlp_out(x))

        bsize, horizon = body_emb.shape[:2]
        pad_mask = torch.ones(bsize, horizon, dtype=torch.bool, device=timestep.device)
        att_list = [1] + ([0] * (horizon - 1))
        att_mask = torch.tensor(att_list, dtype=torch.int32, device=timestep.device)[None, :].expand(bsize, horizon)
        return body_emb, pad_mask, att_mask, adarms_cond

    def embed_hand_suffix(
        self, state: Tensor, noisy_hand_actions: Tensor, timestep: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Embed optional 12-D hand state (+ optional 10-D tactile residual) and 12-D noisy hand actions."""
        embs = []
        att_list: list[int] = []
        bsize, horizon = noisy_hand_actions.shape[:2]
        device = timestep.device

        if self.hand_state_proj is not None:
            s_hand = state[:, self.body_dim : self.body_dim + self.hand_dim].to(self.hand_state_proj.weight.dtype)
            h_state_emb = self.hand_state_proj(s_hand)
            if self.tactile_in_proj is not None:
                t_start = self.body_dim + self.hand_dim
                t_end = t_start + self.config.tactile_dim
                if state.shape[-1] >= t_end:
                    s_tac = state[:, t_start:t_end].to(self.tactile_in_proj.weight.dtype)
                    h_state_emb = h_state_emb + self.tactile_in_proj(s_tac)
            embs.append(h_state_emb[:, None, :])
            # Separate causal block after Body so Body cannot attend to Hand State, while Hand Action can
            att_list.append(1)

        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.hand_action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=device
        ).type(dtype=timestep.dtype)

        hand_act_emb = self.hand_action_in_proj(noisy_hand_actions.to(self.hand_action_in_proj.weight.dtype))
        embs.append(hand_act_emb)
        att_list += [1] + ([0] * (horizon - 1))

        x = F.silu(self.hand_time_mlp_in(time_emb.to(self.hand_time_mlp_in.weight.dtype)))
        adarms_cond = F.silu(self.hand_time_mlp_out(x))

        hand_embs = torch.cat(embs, dim=1)
        total_len = hand_embs.shape[1]
        pad_mask = torch.ones(bsize, total_len, dtype=torch.bool, device=device)
        att_mask = torch.tensor(att_list, dtype=torch.int32, device=device)[None, :].expand(bsize, total_len)
        return hand_embs, pad_mask, att_mask, adarms_cond

    def predict_velocities(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state: Tensor,
        x_body: Tensor,
        x_hand: Tensor,
        timestep: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Uncached 3-branch forward returning `(v_body [B, T, 34], v_hand [B, T, 12])` in float32."""
        if self.training and not self._vlm_trainable():
            with torch.no_grad():
                prefix_embs, prefix_pad, prefix_att = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        else:
            prefix_embs, prefix_pad, prefix_att = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)

        if self.training and not self._body_trainable():
            with torch.no_grad():
                body_embs, body_pad, body_att, body_adarms = self.embed_body_suffix(x_body, timestep)
        else:
            body_embs, body_pad, body_att, body_adarms = self.embed_body_suffix(x_body, timestep)

        hand_embs, hand_pad, hand_att, hand_adarms = self.embed_hand_suffix(state, x_hand, timestep)

        target_dtype = self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        if target_dtype == torch.bfloat16:
            prefix_embs = prefix_embs.to(torch.bfloat16)
            body_embs = body_embs.to(torch.bfloat16)
            hand_embs = hand_embs.to(torch.bfloat16)

        pad_masks = torch.cat([prefix_pad, body_pad, hand_pad], dim=1)
        att_masks = torch.cat([prefix_att, body_att, hand_att], dim=1)

        att_2d = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_4d = self._prepare_attention_masks_4d(att_2d)

        _, body_out, hand_out = self.paligemma_with_expert.forward(
            attention_mask=att_4d,
            position_ids=position_ids,
            inputs_embeds=[prefix_embs, body_embs, hand_embs],
            adarms_cond=[None, body_adarms, hand_adarms],
        )

        horizon = self.config.action_horizon
        body_out = body_out[:, -horizon:].to(torch.float32)
        hand_out = hand_out[:, -horizon:].to(torch.float32)

        net_body = self.action_out_proj(body_out)
        net_hand = self.hand_action_out_proj(hand_out)

        if self.config.x_pred:
            t_exp = timestep[:, None, None].clamp_min(0.05)
            v_body = (x_body - net_body) / t_exp
            v_hand = (x_hand - net_hand) / t_exp
        else:
            v_body = net_body
            v_hand = net_hand
        return v_body, v_hand

    def forward_detailed(
        self,
        observation,
        actions: Tensor,
        noise: Tensor | None = None,
        time: Tensor | None = None,
        *,
        hand_only_loss: bool = False,
    ) -> dict[str, Tensor]:
        """Compute masked, active-element-normalized Body & Hand flow-matching losses."""
        images, img_masks, lang_tokens, lang_masks, state, action_loss_mask = self._preprocess_observation(
            observation, train=True
        )
        bsize = actions.shape[0]
        device = actions.device

        actions_body = actions[..., : self.body_dim]
        actions_hand = actions[..., self.body_dim : self.body_dim + self.hand_dim]

        if noise is None:
            noise = self.sample_noise(actions[..., : self.body_dim + self.hand_dim].shape, device)
        noise_body = noise[..., : self.body_dim]
        noise_hand = noise[..., self.body_dim : self.body_dim + self.hand_dim]

        if time is None:
            time = self.sample_time(bsize, device)

        t_exp = time[:, None, None]
        x_body = t_exp * noise_body + (1.0 - t_exp) * actions_body
        x_hand = t_exp * noise_hand + (1.0 - t_exp) * actions_hand

        if self.config.x_pred:
            denom = t_exp.clamp_min(0.05)
            u_body = (x_body - actions_body) / denom
            u_hand = (x_hand - actions_hand) / denom
        else:
            u_body = noise_body - actions_body
            u_hand = noise_hand - actions_hand

        v_body, v_hand = self.predict_velocities(
            images, img_masks, lang_tokens, lang_masks, state, x_body, x_hand, time
        )

        err_body = F.mse_loss(u_body, v_body, reduction="none")  # [B, T, 34]
        err_hand = F.mse_loss(u_hand, v_hand, reduction="none")  # [B, T, 12]

        if action_loss_mask is not None:
            mask = action_loss_mask.to(device=device, dtype=torch.float32)
            mb = mask[:, None, : self.body_dim].expand_as(err_body)
            mh = mask[:, None, self.body_dim : self.body_dim + self.hand_dim].expand_as(err_hand)
            loss_body = (err_body * mb).sum() / mb.sum().clamp_min(1.0)
            loss_hand = (err_hand * mh).sum() / mh.sum().clamp_min(1.0)
        else:
            loss_body = err_body.mean()
            loss_hand = err_hand.mean()

        if hand_only_loss or self.config.loss_weight_body <= 0.0:
            total_loss = loss_hand
        else:
            wb = float(self.config.loss_weight_body)
            wh = float(self.config.loss_weight_hand)
            total_loss = (wb * loss_body + wh * loss_hand) / max(wb + wh, 1e-6)

        return {
            "loss": total_loss,
            "loss_body": loss_body.detach(),
            "loss_hand": loss_hand.detach(),
            "per_elem_error": torch.cat([err_body.detach(), err_hand.detach()], dim=-1),
        }

    def forward(
        self,
        observation,
        actions: Tensor,
        noise: Tensor | None = None,
        time: Tensor | None = None,
        *,
        hand_only_loss: bool = False,
        return_dict: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        out = self.forward_detailed(observation, actions, noise=noise, time=time, hand_only_loss=hand_only_loss)
        if return_dict:
            return out
        return out["loss"]

    @staticmethod
    def _build_rtc_prefix_weights(
        horizon: int,
        inference_delay: int,
        execution_horizon: int,
        valid_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        schedule: str = "exp",
    ) -> Tensor:
        """Build Inference-Time RTC soft-masking weights W in [0, 1] of shape [1, H, 1].

        Follows Physical Intelligence's Real-Time Chunking (Black et al., 2025, Eq. 6):
          - [0, d): 1.0 (frozen committed prefix executing during inference delay)
          - [d, H - s): smooth decay from 1.0 down to 0.0 (exp / linear / cosine)
          - [H - s, H): 0.0 (free tail driven purely by fresh observation)
          - [valid_len, H): 0.0 (never guide past valid remaining frames of previous chunk)
        """
        d = max(0, min(int(inference_delay), horizon - 1))
        s = max(1, min(int(execution_horizon), max(1, horizon - d)))
        end = max(d, horizon - s)
        vlen = max(0, min(int(valid_len), horizon))

        idx = torch.arange(horizon, device=device, dtype=torch.float32)
        w = torch.zeros(horizon, device=device, dtype=torch.float32)
        if d > 0:
            w[:d] = 1.0
        if end > d:
            # c goes linearly from 1.0 at i=d down to 0.0 at i=end
            c = ((float(end) - idx[d:end]) / float(end - d)).clamp(0.0, 1.0)
            sched = (schedule or "exp").lower()
            if sched == "linear":
                w[d:end] = c
            elif sched == "cosine":
                w[d:end] = 0.5 * (1.0 - torch.cos(math.pi * c))
            else:
                # Paper Eq. 6: c * (exp(c) - 1) / (e - 1)
                w[d:end] = c * torch.expm1(c) / (math.e - 1.0)
        if vlen < horizon:
            w[vlen:] = 0.0
        return w.to(dtype=dtype).view(1, horizon, 1)

    def _compute_prefix_kv_tensors(
        self,
        images: list[Tensor],
        img_masks: list[Tensor],
        lang_tokens: Tensor,
        lang_masks: Tensor,
    ) -> tuple[Tensor, tuple[tuple[Tensor, Tensor], ...]]:
        """Run VLM prefix once and return (prefix_pad_masks, tuple_of_(k,v)_per_layer)."""
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        target_dtype = self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        if target_dtype == torch.bfloat16:
            prefix_embs = prefix_embs.to(torch.bfloat16)

        prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_4d = self._prepare_attention_masks_4d(prefix_att_2d)

        _, past_key_values = self.paligemma_with_expert.forward_prefix_cache(
            prefix_embeds=prefix_embs,
            attention_mask=prefix_att_4d,
            position_ids=prefix_pos_ids,
        )
        num_layers = self.paligemma_with_expert.paligemma.config.text_config.num_hidden_layers
        kv_tuple = tuple((past_key_values[i][0], past_key_values[i][1]) for i in range(num_layers))
        return prefix_pad_masks, kv_tuple

    def _denoise_step_tensors(
        self,
        state: Tensor,
        prefix_pad_masks: Tensor,
        prefix_kv_tuple: tuple[tuple[Tensor, Tensor], ...],
        x_body: Tensor,
        x_hand: Tensor,
        timestep: Tensor,
    ) -> tuple[Tensor, Tensor]:
        body_embs, body_pad, body_att, body_adarms = self.embed_body_suffix(x_body, timestep)
        hand_embs, hand_pad, hand_att, hand_adarms = self.embed_hand_suffix(state, x_hand, timestep)

        target_dtype = self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        if target_dtype == torch.bfloat16:
            body_embs = body_embs.to(torch.bfloat16)
            hand_embs = hand_embs.to(torch.bfloat16)

        suffix_pad = torch.cat([body_pad, hand_pad], dim=1)
        suffix_att = torch.cat([body_att, hand_att], dim=1)

        bsize, prefix_len = prefix_pad_masks.shape
        suffix_len = suffix_pad.shape[1]

        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(bsize, suffix_len, prefix_len)
        suffix_att_2d = make_att_2d_masks(suffix_pad, suffix_att)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
        full_att_4d = self._prepare_attention_masks_4d(full_att_2d)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        suffix_pos_ids = prefix_offsets + torch.cumsum(suffix_pad, dim=1) - 1

        body_out, hand_out = self.paligemma_with_expert.forward_suffix_cached(
            prefix_past_key_values=prefix_kv_tuple,
            suffix_embeds=[body_embs, hand_embs],
            suffix_attention_mask=full_att_4d,
            suffix_position_ids=suffix_pos_ids,
            suffix_adarms_cond=[body_adarms, hand_adarms],
        )

        horizon = self.config.action_horizon
        net_body = self.action_out_proj(body_out[:, -horizon:].to(torch.float32))
        net_hand = self.hand_action_out_proj(hand_out[:, -horizon:].to(torch.float32))

        if self.config.x_pred:
            t_exp = timestep[:, None, None].clamp_min(0.05)
            return (x_body - net_body) / t_exp, (x_hand - net_hand) / t_exp
        return net_body, net_hand

    def denoise_step_cached(
        self,
        state: Tensor,
        prefix_pad_masks: Tensor,
        past_key_values,
        x_body: Tensor,
        x_hand: Tensor,
        timestep: Tensor,
    ) -> tuple[Tensor, Tensor]:
        return self._denoise_step_tensors(state, prefix_pad_masks, past_key_values, x_body, x_hand, timestep)

    def sample_actions(
        self,
        device,
        observation,
        noise: Tensor | None = None,
        num_steps: int = 10,
        use_kv_cache: bool = True,
        action_prefix: Tensor | None = None,
        inference_delay: int | None = None,
        execution_horizon: int | None = None,
        max_guidance_weight: float = 5.0,
        rtc_schedule: str = "exp",
        **kwargs,
    ) -> Tensor:
        """Synchronized N-step Euler denoising returning `[B, action_horizon, 46]`.

        Supports:
          - Dynamic `num_steps` with zero torch.compile recompilation (per-step compilation).
          - Training-free Inference-Time RTC (Pseudoinverse Guidance in OpenPI t:1->0 flow convention)
            when `action_prefix` (already in normalized model space) is provided.
        """
        num_steps = max(1, int(num_steps))
        dev = torch.device(device)
        if (
            not self.training
            and not self.inference_compile_enabled
            and dev.type == "cuda"
            and os.environ.get("TORCH_COMPILE_DISABLE", "0") != "1"
        ):
            self.compile_for_inference()

        bsize = observation.state.shape[0]
        horizon = self.config.action_horizon
        total_dim = self.body_dim + self.hand_dim

        with torch.no_grad():
            if noise is None:
                noise = self.sample_noise((bsize, horizon, total_dim), dev)
            else:
                noise = noise.to(device=dev, dtype=torch.float32)

            images, img_masks, lang_tokens, lang_masks, state, _ = self._preprocess_observation(
                observation, train=False
            )

            dt_scalar = -1.0 / float(num_steps)
            x_body = noise[..., : self.body_dim].contiguous()
            x_hand = noise[..., self.body_dim : total_dim].contiguous()

            if not use_kv_cache:
                for step_idx in range(num_steps):
                    t_scalar = 1.0 - float(step_idx) / float(num_steps)
                    t_tensor = torch.full((bsize,), t_scalar, dtype=torch.float32, device=dev)
                    v_b, v_h = self.predict_velocities(
                        images, img_masks, lang_tokens, lang_masks, state, x_body, x_hand, t_tensor
                    )
                    x_body = x_body + dt_scalar * v_b
                    x_hand = x_hand + dt_scalar * v_h
                return torch.cat([x_body, x_hand], dim=-1)

            prefix_fn = self._compiled_prefix_step if self._compiled_prefix_step is not None else self._compute_prefix_kv_tensors
            denoise_fn = self._compiled_denoise_step if self._compiled_denoise_step is not None else self._denoise_step_tensors

            # Static VLM prefix KV cache computed once under no_grad (never backpropagated in RTC!)
            if self._compiled_prefix_step is not None:
                torch.compiler.cudagraph_mark_step_begin()
            prefix_pad_masks, prefix_kv_tuple = prefix_fn(images, img_masks, lang_tokens, lang_masks)
            prefix_pad_masks = prefix_pad_masks.detach().clone()
            prefix_kv_tuple = tuple((k.detach().clone(), v.detach().clone()) for (k, v) in prefix_kv_tuple)

            # Determine whether Inference-Time RTC guidance is active
            use_rtc = (
                action_prefix is not None
                and isinstance(action_prefix, Tensor)
                and action_prefix.numel() > 0
                and float(max_guidance_weight) > 0.0
            )
            prefix_body = None
            prefix_hand = None
            rtc_weights = None
            if use_rtc:
                ap = action_prefix.to(device=dev, dtype=torch.float32)
                if ap.ndim == 2:
                    ap = ap.unsqueeze(0)
                if ap.shape[0] == 1 and bsize > 1:
                    ap = ap.expand(bsize, -1, -1)
                valid_len = min(int(ap.shape[1]), horizon)
                padded = torch.zeros((bsize, horizon, total_dim), device=dev, dtype=torch.float32)
                d_copy = min(int(ap.shape[-1]), total_dim)
                padded[:, :valid_len, :d_copy] = ap[:, :valid_len, :d_copy]
                prefix_body = padded[..., : self.body_dim].contiguous()
                prefix_hand = padded[..., self.body_dim : total_dim].contiguous()

                d_eff = int(inference_delay) if inference_delay is not None else min(4, valid_len)
                s_eff = int(execution_horizon) if execution_horizon is not None else max(1, min(15, horizon - d_eff))
                rtc_weights = self._build_rtc_prefix_weights(
                    horizon=horizon,
                    inference_delay=d_eff,
                    execution_horizon=s_eff,
                    valid_len=valid_len,
                    device=dev,
                    dtype=torch.float32,
                    schedule=rtc_schedule,
                )
                if float(rtc_weights.max().item()) <= 0.0:
                    use_rtc = False

            if not use_rtc:
                for step_idx in range(num_steps):
                    t_scalar = 1.0 - float(step_idx) / float(num_steps)
                    t_tensor = torch.full((bsize,), t_scalar, dtype=torch.float32, device=dev)
                    if self._compiled_denoise_step is not None:
                        torch.compiler.cudagraph_mark_step_begin()
                    v_b, v_h = denoise_fn(state, prefix_pad_masks, prefix_kv_tuple, x_body, x_hand, t_tensor)
                    x_body = x_body + dt_scalar * v_b
                    x_hand = x_hand + dt_scalar * v_h
                return torch.cat([x_body, x_hand], dim=-1)

        # Inference-Time RTC guided Euler denoising (OpenPI t:1->0 convention, dt < 0)
        beta_max = float(max_guidance_weight)
        stability_cap = 0.85 / abs(dt_scalar)
        for step_idx in range(num_steps):
            t_scalar = 1.0 - float(step_idx) / float(num_steps)  # 1.0 -> 1/N
            tau = 1.0 - t_scalar                                 # 0.0 -> (N-1)/N
            inv_r2 = (tau * tau + t_scalar * t_scalar) / max(t_scalar * t_scalar, 1e-6)
            c_raw = beta_max if tau <= 1e-6 else ((t_scalar / tau) * inv_r2)
            gamma = min(beta_max, c_raw, stability_cap)

            t_tensor = torch.full((bsize,), t_scalar, dtype=torch.float32, device=dev)
            with torch.enable_grad():
                xb_in = x_body.detach().requires_grad_(True)
                xh_in = x_hand.detach().requires_grad_(True)
                if self._compiled_denoise_step is not None:
                    torch.compiler.cudagraph_mark_step_begin()
                v_b, v_h = denoise_fn(state, prefix_pad_masks, prefix_kv_tuple, xb_in, xh_in, t_tensor)
                # Clean target prediction under x_t = t*noise + (1-t)*x_0, v_t = noise - x_0
                x0_b = xb_in - t_scalar * v_b
                x0_h = xh_in - t_scalar * v_h
                err_b = (prefix_body - x0_b).detach() * rtc_weights
                err_h = (prefix_hand - x0_h).detach() * rtc_weights
                vjp_loss = (x0_b * err_b).sum() + (x0_h * err_h).sum()
                g_b, g_h = torch.autograd.grad(vjp_loss, (xb_in, xh_in), retain_graph=False, create_graph=False)

            with torch.no_grad():
                v_b_guided = v_b.detach() - gamma * g_b
                v_h_guided = v_h.detach() - gamma * g_h
                x_body = (x_body + dt_scalar * v_b_guided).detach()
                x_hand = (x_hand + dt_scalar * v_h_guided).detach()

        return torch.cat([x_body, x_hand], dim=-1)

    def init_from_checkpoint(
        self,
        weight_path: str,
        init_source: Literal["openhlm", "dual_ckpt", "pi05_base"] = "openhlm",
        device: str = "cpu",
    ) -> None:
        """Initialize model weights from an OpenHLM 34D checkpoint, a Stage-1 Dual checkpoint, or 32D pi05_base."""
        safetensors_file = (
            os.path.join(weight_path, "model.safetensors") if os.path.isdir(weight_path) else weight_path
        )
        if not os.path.exists(safetensors_file):
            raise FileNotFoundError(f"Checkpoint file not found: {safetensors_file}")

        if init_source == "dual_ckpt":
            state_dict = safetensors.torch.load_file(safetensors_file, device=device)
            missing, unexpected = self.load_state_dict(state_dict, strict=False)
            # Filter benign tied-embedding alias & optional newly enabled tactile_in_proj
            allowed_missing = {
                "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight",
                "paligemma_with_expert.paligemma.lm_head.weight",
                "tactile_in_proj.weight",
                "tactile_in_proj.bias",
            }
            bad_missing = [k for k in missing if k not in allowed_missing]
            if bad_missing or unexpected:
                raise RuntimeError(
                    f"Dual checkpoint load mismatch: missing={bad_missing[:10]}, unexpected={unexpected[:10]}"
                )
            logging.info(f"Loaded full Dual-Expert checkpoint from {safetensors_file}")
            return

        state_dict = safetensors.torch.load_file(safetensors_file, device=device)

        if init_source == "pi05_base":
            # Expand 32-D action_in_proj / action_out_proj to body_dim (34) via Xavier weight surgery
            in_w = state_dict.get("action_in_proj.weight")
            if in_w is not None and in_w.shape[1] < self.body_dim:
                old_d = in_w.shape[1]
                new_in = torch.empty((in_w.shape[0], self.body_dim), dtype=in_w.dtype, device=in_w.device)
                nn.init.xavier_uniform_(new_in)
                new_in[:, :old_d] = in_w
                state_dict["action_in_proj.weight"] = new_in
            out_w = state_dict.get("action_out_proj.weight")
            out_b = state_dict.get("action_out_proj.bias")
            if out_w is not None and out_w.shape[0] < self.body_dim:
                old_d = out_w.shape[0]
                new_out = torch.empty((self.body_dim, out_w.shape[1]), dtype=out_w.dtype, device=out_w.device)
                nn.init.xavier_uniform_(new_out)
                new_out[:old_d, :] = out_w
                state_dict["action_out_proj.weight"] = new_out
                if out_b is not None:
                    new_b = torch.zeros((self.body_dim,), dtype=out_b.dtype, device=out_b.device)
                    new_b[:old_d] = out_b
                    state_dict["action_out_proj.bias"] = new_b

        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys loading {init_source} checkpoint: {unexpected[:10]}")

        non_hand_missing = [
            k
            for k in missing
            if "hand" not in k
            and "tactile" not in k
            and k
            not in {
                "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight",
                "paligemma_with_expert.paligemma.lm_head.weight",
            }
        ]
        if non_hand_missing:
            raise RuntimeError(f"Missing VLM/Body keys from {init_source} checkpoint: {non_hand_missing[:10]}")

        # Initialize Hand Expert from Body Expert prior if requested and shapes match
        if self.config.hand_init == "copy_body":
            body_sd = self.paligemma_with_expert.gemma_expert.model.state_dict()
            hand_sd = self.paligemma_with_expert.gemma_hand_expert.model.state_dict()
            if all(k in hand_sd and hand_sd[k].shape == v.shape for k, v in body_sd.items()):
                self.paligemma_with_expert.gemma_hand_expert.model.load_state_dict(body_sd)
                self.hand_time_mlp_in.load_state_dict(self.time_mlp_in.state_dict())
                self.hand_time_mlp_out.load_state_dict(self.time_mlp_out.state_dict())
                logging.info("Copied pretrained OpenHLM Body Expert weights into Hand Expert (copy_body).")
            else:
                logging.warning("Hand Expert architecture differs from Body Expert; keeping random Hand init.")
        self._reset_hand_projections()
        logging.info(f"Initialized PI0DualExpertPytorch from {init_source} checkpoint: {safetensors_file}")

    def configure_trainable_and_param_groups(
        self,
        stage: Literal["hand_warmup", "joint"],
        peak_lr: float,
        *,
        lr_mult_vlm: float = 0.1,
        lr_mult_body: float = 0.5,
        lr_mult_hand: float = 1.0,
        freeze_vision_tower: bool = False,
    ) -> list[dict]:
        """Set `requires_grad` BEFORE DDP wrapping and return layered-LR optimizer parameter groups."""
        vlm_params: list[nn.Parameter] = []
        body_params: list[nn.Parameter] = []
        hand_params: list[nn.Parameter] = []

        seen_ids: set[int] = set()
        for name, param in self.named_parameters():
            if id(param) in seen_ids:
                continue
            seen_ids.add(id(param))

            # Never train the unused 257k-vocab Gemma expert lm_head
            if "gemma_expert.lm_head" in name:
                param.requires_grad_(False)
                continue

            is_hand = (
                "gemma_hand_expert" in name
                or name.startswith("hand_")
                or name.startswith("tactile_")
            )
            is_body = (
                "gemma_expert." in name
                or name.startswith("action_in_proj")
                or name.startswith("action_out_proj")
                or name.startswith("time_mlp_")
            )

            if is_hand:
                param.requires_grad_(True)
                hand_params.append(param)
            elif is_body:
                trainable = stage == "joint"
                param.requires_grad_(trainable)
                if trainable:
                    body_params.append(param)
            else:
                # VLM (SigLIP + PaliGemma language model)
                trainable = (stage == "joint") and (lr_mult_vlm > 0.0)
                if freeze_vision_tower and "vision_tower" in name:
                    trainable = False
                param.requires_grad_(trainable)
                if trainable:
                    vlm_params.append(param)

        groups: list[dict] = []
        if vlm_params:
            lr_v = peak_lr * lr_mult_vlm
            groups.append({"params": vlm_params, "lr": lr_v, "initial_lr": lr_v, "group_name": "vlm"})
        if body_params:
            lr_b = peak_lr * lr_mult_body
            groups.append({"params": body_params, "lr": lr_b, "initial_lr": lr_b, "group_name": "body"})
        if hand_params:
            lr_h = peak_lr * lr_mult_hand
            groups.append({"params": hand_params, "lr": lr_h, "initial_lr": lr_h, "group_name": "hand"})

        logging.info(
            "Configured Dual-Expert stage=%s | trainable tensors: vlm=%d, body=%d, hand=%d",
            stage,
            len(vlm_params),
            len(body_params),
            len(hand_params),
        )
        return groups
