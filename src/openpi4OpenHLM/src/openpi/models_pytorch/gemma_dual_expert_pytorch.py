"""3-Branch Mixture-of-Transformers (PaliGemma VLM + Body Expert + Hand Expert) in PyTorch.

Preserves exact OpenHLM attribute names (`self.paligemma`, `self.gemma_expert`) so pretrained
OpenHLM / Pi0.5 checkpoints load without key remapping, while adding `self.gemma_hand_expert`
(without allocating an unused 257k-vocab `lm_head`).
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from transformers import GemmaForCausalLM, PaliGemmaForConditionalGeneration
from transformers.models.auto import CONFIG_MAPPING
from transformers.models.gemma import modeling_gemma


class PaliGemmaWithBodyHandExpertsModel(nn.Module):
    def __init__(
        self,
        vlm_config,
        body_expert_config,
        hand_expert_config,
        use_adarms: list[bool] | None = None,
        precision: Literal["bfloat16", "float32"] = "bfloat16",
    ):
        if use_adarms is None:
            use_adarms = [False, True, True]
        super().__init__()

        if not (vlm_config.depth == body_expert_config.depth == hand_expert_config.depth):
            raise ValueError(
                f"All 3 MoT branches must share depth; got {vlm_config.depth}, "
                f"{body_expert_config.depth}, {hand_expert_config.depth}"
            )
        if not (
            vlm_config.num_heads == body_expert_config.num_heads == hand_expert_config.num_heads
            and vlm_config.num_kv_heads == body_expert_config.num_kv_heads == hand_expert_config.num_kv_heads
            and vlm_config.head_dim == body_expert_config.head_dim == hand_expert_config.head_dim
        ):
            raise ValueError("All 3 MoT branches must share num_heads, num_kv_heads, and head_dim.")

        vlm_config_hf = CONFIG_MAPPING["paligemma"]()
        vlm_config_hf._vocab_size = 257152  # noqa: SLF001
        vlm_config_hf.image_token_index = 257152
        vlm_config_hf.text_config.hidden_size = vlm_config.width
        vlm_config_hf.text_config.intermediate_size = vlm_config.mlp_dim
        vlm_config_hf.text_config.num_attention_heads = vlm_config.num_heads
        vlm_config_hf.text_config.head_dim = vlm_config.head_dim
        vlm_config_hf.text_config.num_hidden_layers = vlm_config.depth
        vlm_config_hf.text_config.num_key_value_heads = vlm_config.num_kv_heads
        vlm_config_hf.text_config.hidden_activation = "gelu_pytorch_tanh"
        vlm_config_hf.text_config.torch_dtype = "float32"
        vlm_config_hf.text_config.vocab_size = 257152
        vlm_config_hf.text_config.use_adarms = use_adarms[0]
        vlm_config_hf.text_config.adarms_cond_dim = vlm_config.width if use_adarms[0] else None
        vlm_config_hf.vision_config.intermediate_size = 4304
        vlm_config_hf.vision_config.projection_dim = vlm_config.width
        vlm_config_hf.vision_config.projector_hidden_act = "gelu_fast"
        vlm_config_hf.vision_config.torch_dtype = "float32"
        if vlm_config.width < 256:
            # Lightweight vision tower for `dummy` unit tests only (never triggered for gemma_2b)
            vlm_config_hf.vision_config.hidden_size = vlm_config.width
            vlm_config_hf.vision_config.intermediate_size = vlm_config.mlp_dim
            vlm_config_hf.vision_config.num_hidden_layers = 2
            vlm_config_hf.vision_config.num_attention_heads = 4
            vlm_config_hf.vision_config.patch_size = 32

        body_expert_config_hf = CONFIG_MAPPING["gemma"](
            head_dim=body_expert_config.head_dim,
            hidden_size=body_expert_config.width,
            intermediate_size=body_expert_config.mlp_dim,
            num_attention_heads=body_expert_config.num_heads,
            num_hidden_layers=body_expert_config.depth,
            num_key_value_heads=body_expert_config.num_kv_heads,
            vocab_size=257152,
            hidden_activation="gelu_pytorch_tanh",
            torch_dtype="float32",
            use_adarms=use_adarms[1],
            adarms_cond_dim=body_expert_config.width if use_adarms[1] else None,
        )

        hand_expert_config_hf = CONFIG_MAPPING["gemma"](
            head_dim=hand_expert_config.head_dim,
            hidden_size=hand_expert_config.width,
            intermediate_size=hand_expert_config.mlp_dim,
            num_attention_heads=hand_expert_config.num_heads,
            num_hidden_layers=hand_expert_config.depth,
            num_key_value_heads=hand_expert_config.num_kv_heads,
            vocab_size=257152,
            hidden_activation="gelu_pytorch_tanh",
            torch_dtype="float32",
            use_adarms=use_adarms[2],
            adarms_cond_dim=hand_expert_config.width if use_adarms[2] else None,
        )

        self.paligemma = PaliGemmaForConditionalGeneration(config=vlm_config_hf)
        self.gemma_expert = GemmaForCausalLM(config=body_expert_config_hf)
        self.gemma_expert.model.embed_tokens = None
        # Keep gemma_expert.lm_head only for checkpoint key compatibility, but never train it
        self.gemma_expert.lm_head.requires_grad_(False)

        self.gemma_hand_expert = GemmaForCausalLM(config=hand_expert_config_hf)
        self.gemma_hand_expert.model.embed_tokens = None
        # Drop unused 257k-vocab lm_head (~263M dead params) on the new Hand Expert
        self.gemma_hand_expert.lm_head = None

        self.gradient_checkpointing = False
        self.to_bfloat16_for_selected_params(precision)

    def to_bfloat16_for_selected_params(self, precision: Literal["bfloat16", "float32"] = "bfloat16"):
        if precision == "bfloat16":
            self.to(dtype=torch.bfloat16)
        elif precision == "float32":
            self.to(dtype=torch.float32)
            return
        else:
            raise ValueError(f"Invalid precision: {precision}")

        params_to_keep_float32 = [
            "vision_tower.vision_model.embeddings.patch_embedding.weight",
            "vision_tower.vision_model.embeddings.patch_embedding.bias",
            "vision_tower.vision_model.embeddings.position_embedding.weight",
            "input_layernorm",
            "post_attention_layernorm",
            "model.norm",
        ]
        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    def embed_image(self, image: torch.Tensor):
        return self.paligemma.model.get_image_features(image)

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.paligemma.language_model.embed_tokens(tokens)

    def forward_prefix_cache(
        self,
        prefix_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.LongTensor,
    ):
        """Compute VLM prefix KV cache once before iterative Euler denoising."""
        self.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
        prefix_output = self.paligemma.language_model.forward(
            inputs_embeds=prefix_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=True,
            adarms_cond=None,
        )
        return prefix_output.last_hidden_state, prefix_output.past_key_values

    def forward_suffix_cached(
        self,
        prefix_past_key_values,
        suffix_embeds: list[torch.Tensor],
        suffix_attention_mask: torch.Tensor,
        suffix_position_ids: torch.LongTensor,
        suffix_adarms_cond: list[torch.Tensor | None],
    ) -> list[torch.Tensor]:
        """Run one synchronized denoising step for [Body, Hand] reusing read-only VLM prefix KV cache.

        Args:
            prefix_past_key_values: DynamicCache from `forward_prefix_cache` (read-only; NOT mutated).
            suffix_embeds: `[body_embs, hand_embs]` of lengths `[L_b, L_h]`.
            suffix_attention_mask: 4D additive float mask `[B, 1, L_b + L_h, L_pref + L_b + L_h]`.
            suffix_position_ids: `[B, L_b + L_h]` RoPE positions offset by valid prefix token count.
            suffix_adarms_cond: `[body_adarms, hand_adarms]`.
        Returns:
            `[body_out, hand_out]` after all transformer layers and final RMSNorms.
        """
        suffix_models = [self.gemma_expert.model, self.gemma_hand_expert.model]
        num_layers = self.paligemma.config.text_config.num_hidden_layers
        num_heads = self.paligemma.config.text_config.num_attention_heads

        cur_embeds = suffix_embeds
        for layer_idx in range(num_layers):
            query_states = []
            key_states = []
            value_states = []
            gates = []

            for i, hidden_states in enumerate(cur_embeds):
                layer = suffix_models[i].layers[layer_idx]
                normed, gate = layer.input_layernorm(hidden_states, cond=suffix_adarms_cond[i])
                gates.append(gate)

                input_shape = normed.shape[:-1]
                hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
                query_states.append(layer.self_attn.q_proj(normed).view(hidden_shape).transpose(1, 2))
                key_states.append(layer.self_attn.k_proj(normed).view(hidden_shape).transpose(1, 2))
                value_states.append(layer.self_attn.v_proj(normed).view(hidden_shape).transpose(1, 2))

            q_suf = torch.cat(query_states, dim=2)
            k_suf = torch.cat(key_states, dim=2)
            v_suf = torch.cat(value_states, dim=2)

            dummy_tensor = torch.zeros(
                q_suf.shape[0], q_suf.shape[2], q_suf.shape[-1], device=q_suf.device, dtype=q_suf.dtype
            )
            cos, sin = self.paligemma.model.language_model.rotary_emb(dummy_tensor, suffix_position_ids)
            q_suf, k_suf = modeling_gemma.apply_rotary_pos_emb(q_suf, k_suf, cos, sin, unsqueeze_dim=1)

            k_pref, v_pref = prefix_past_key_values[layer_idx]
            if k_pref.dtype != k_suf.dtype:
                k_pref = k_pref.to(k_suf.dtype)
                v_pref = v_pref.to(v_suf.dtype)

            k_all = torch.cat([k_pref, k_suf], dim=2)
            v_all = torch.cat([v_pref, v_suf], dim=2)

            vlm_attn = self.paligemma.language_model.layers[layer_idx].self_attn
            att_output, _ = modeling_gemma.eager_attention_forward(
                vlm_attn,
                q_suf,
                k_all,
                v_all,
                suffix_attention_mask,
                vlm_attn.scaling,
            )
            head_dim = vlm_attn.head_dim
            att_output = att_output.reshape(q_suf.shape[0], -1, num_heads * head_dim)

            next_embeds = []
            start_pos = 0
            for i, hidden_states in enumerate(cur_embeds):
                layer = suffix_models[i].layers[layer_idx]
                end_pos = start_pos + hidden_states.shape[1]
                seg = att_output[:, start_pos:end_pos]
                if seg.dtype != layer.self_attn.o_proj.weight.dtype:
                    seg = seg.to(layer.self_attn.o_proj.weight.dtype)
                out_emb = layer.self_attn.o_proj(seg)
                out_emb = modeling_gemma._gated_residual(hidden_states, out_emb, gates[i])  # noqa: SLF001
                after_first_res = out_emb.clone()
                out_emb, gate = layer.post_attention_layernorm(out_emb, cond=suffix_adarms_cond[i])
                if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
                    out_emb = out_emb.to(dtype=torch.bfloat16)
                out_emb = layer.mlp(out_emb)
                out_emb = modeling_gemma._gated_residual(after_first_res, out_emb, gate)  # noqa: SLF001
                next_embeds.append(out_emb)
                start_pos = end_pos
            cur_embeds = next_embeds

        final_outs = []
        for i, hidden_states in enumerate(cur_embeds):
            out_emb, _ = suffix_models[i].norm(hidden_states, cond=suffix_adarms_cond[i])
            final_outs.append(out_emb)
        return final_outs

    def forward(
        self,
        attention_mask: torch.Tensor,
        position_ids: torch.LongTensor,
        inputs_embeds: list[torch.Tensor],
        adarms_cond: list[torch.Tensor | None] | None = None,
    ) -> list[torch.Tensor]:
        """Uncached 3-branch joint forward pass over `[prefix_embs, body_embs, hand_embs]`."""
        if len(inputs_embeds) != 3:
            raise ValueError(f"Expected 3 branches [prefix, body, hand], got {len(inputs_embeds)}")
        if adarms_cond is None:
            adarms_cond = [None, None, None]

        all_models = [self.paligemma.language_model, self.gemma_expert.model, self.gemma_hand_expert.model]
        num_layers = self.paligemma.config.text_config.num_hidden_layers
        num_heads = self.paligemma.config.text_config.num_attention_heads

        use_gc = bool(
            self.training
            and (
                self.gradient_checkpointing
                or getattr(self.gemma_expert.model, "gradient_checkpointing", False)
                or getattr(self.gemma_hand_expert.model, "gradient_checkpointing", False)
            )
        )

        def compute_layer_complete(layer_idx, cur_inputs, att_mask, pos_ids, conds):
            models = [self.paligemma.language_model, self.gemma_expert.model, self.gemma_hand_expert.model]
            query_states = []
            key_states = []
            value_states = []
            gates = []

            for i, hidden_states in enumerate(cur_inputs):
                layer = models[i].layers[layer_idx]
                normed, gate = layer.input_layernorm(hidden_states, cond=conds[i])
                gates.append(gate)

                input_shape = normed.shape[:-1]
                hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
                query_states.append(layer.self_attn.q_proj(normed).view(hidden_shape).transpose(1, 2))
                key_states.append(layer.self_attn.k_proj(normed).view(hidden_shape).transpose(1, 2))
                value_states.append(layer.self_attn.v_proj(normed).view(hidden_shape).transpose(1, 2))

            q_all = torch.cat(query_states, dim=2)
            k_all = torch.cat(key_states, dim=2)
            v_all = torch.cat(value_states, dim=2)

            dummy_tensor = torch.zeros(
                q_all.shape[0], q_all.shape[2], q_all.shape[-1], device=q_all.device, dtype=q_all.dtype
            )
            cos, sin = self.paligemma.model.language_model.rotary_emb(dummy_tensor, pos_ids)
            q_all, k_all = modeling_gemma.apply_rotary_pos_emb(q_all, k_all, cos, sin, unsqueeze_dim=1)

            vlm_attn = self.paligemma.language_model.layers[layer_idx].self_attn
            att_output, _ = modeling_gemma.eager_attention_forward(
                vlm_attn,
                q_all,
                k_all,
                v_all,
                att_mask,
                vlm_attn.scaling,
            )
            head_dim = vlm_attn.head_dim
            att_output = att_output.reshape(q_all.shape[0], -1, num_heads * head_dim)

            outputs_embeds = []
            start_pos = 0
            for i, hidden_states in enumerate(cur_inputs):
                layer = models[i].layers[layer_idx]
                end_pos = start_pos + hidden_states.shape[1]
                seg = att_output[:, start_pos:end_pos]
                if seg.dtype != layer.self_attn.o_proj.weight.dtype:
                    seg = seg.to(layer.self_attn.o_proj.weight.dtype)
                out_emb = layer.self_attn.o_proj(seg)
                out_emb = modeling_gemma._gated_residual(hidden_states, out_emb, gates[i])  # noqa: SLF001
                after_first_residual = out_emb.clone()
                out_emb, gate = layer.post_attention_layernorm(out_emb, cond=conds[i])
                if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
                    out_emb = out_emb.to(dtype=torch.bfloat16)
                out_emb = layer.mlp(out_emb)
                out_emb = modeling_gemma._gated_residual(after_first_residual, out_emb, gate)  # noqa: SLF001
                outputs_embeds.append(out_emb)
                start_pos = end_pos

            return outputs_embeds

        cur_embeds = inputs_embeds
        for layer_idx in range(num_layers):
            if use_gc:
                cur_embeds = torch.utils.checkpoint.checkpoint(
                    compute_layer_complete,
                    layer_idx,
                    cur_embeds,
                    attention_mask,
                    position_ids,
                    adarms_cond,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                cur_embeds = compute_layer_complete(layer_idx, cur_embeds, attention_mask, position_ids, adarms_cond)

        def compute_final_norms(final_inputs, conds):
            outs = []
            for i, hidden_states in enumerate(final_inputs):
                out_emb, _ = all_models[i].norm(hidden_states, cond=conds[i])
                outs.append(out_emb)
            return outs

        if use_gc:
            return torch.utils.checkpoint.checkpoint(
                compute_final_norms, cur_embeds, adarms_cond, use_reentrant=False, preserve_rng_state=False
            )
        return compute_final_norms(cur_embeds, adarms_cond)
