"""Megatron-to-HF weight converter for HY4-Flash (`hy_v4_flash`) -> SGLang sync."""

from __future__ import annotations

import re

_DIRECT_TO_HF = {
    "module.module.embedding.word_embeddings.weight": "model.embed_tokens.weight",
    "module.module.output_layer.weight": "lm_head.weight",
    "module.module.decoder.final_layernorm.weight": "model.norm.weight",
    "module.module.decoder.hc_head_contraction.hc_head_fn": "model.hc_head.hc_head_fn",
    "module.module.decoder.hc_head_contraction.hc_head_base": "model.hc_head.hc_head_base",
    "module.module.decoder.hc_head_contraction.hc_head_scale": "model.hc_head.hc_head_scale",
}

_LAYER_SIMPLE_TO_HF = {
    "input_layernorm.weight": "input_layernorm.weight",
    "pre_mlp_layernorm.weight": "post_attention_layernorm.weight",
    # iHC
    "self_attention_hyper_connection.hc_fn": "hc_attn_layer.hc_pre.hc_fn",
    "self_attention_hyper_connection.hc_base": "hc_attn_layer.hc_pre.hc_base",
    "self_attention_hyper_connection.hc_scale": "hc_attn_layer.hc_pre.hc_scale",
    "mlp_hyper_connection.hc_fn": "hc_mlp_layer.hc_pre.hc_fn",
    "mlp_hyper_connection.hc_base": "hc_mlp_layer.hc_pre.hc_base",
    "mlp_hyper_connection.hc_scale": "hc_mlp_layer.hc_pre.hc_scale",
    # Attention
    "self_attention.linear_q_down_proj.weight": "self_attn.q_a_proj.weight",
    "self_attention.q_layernorm.weight": "self_attn.q_a_layernorm.weight",
    "self_attention.linear_q_up_proj.weight": "self_attn.q_b_proj.weight",
    "self_attention.linear_kv_down_proj.weight": "self_attn.kv_a_proj_with_mqa.weight",
    "self_attention.kv_layernorm.weight": "self_attn.kv_a_layernorm.weight",
    "self_attention.linear_kv_up_proj.weight": "self_attn.kv_b_proj.weight",
    "self_attention.linear_gate.weight": "self_attn.linear_gate.weight",
    "self_attention.linear_proj.weight": "self_attn.o_proj.weight",
    "self_attention.post_proj_norm.weight": "self_attn.post_proj_norm.weight",
    "self_attention.learnable_sink_param": "self_attn.learnable_sink_param",
    # CompressedIndexer
    "self_attention.compressed_indexer.query_projection.weight": "self_attn.compressed_indexer.query_projection.weight",
    "self_attention.compressed_indexer.token_key_projection.weight": "self_attn.compressed_indexer.token_key_projection.weight",
    "self_attention.compressed_indexer.token_key_norm.weight": "self_attn.compressed_indexer.token_key_norm.weight",
    "self_attention.compressed_indexer.head_weight_projection.weight": "self_attn.compressed_indexer.head_weight_projection.weight",
    "self_attention.compressed_indexer.intra_group_ape": "self_attn.compressed_indexer.intra_group_ape",
    "self_attention.compressed_indexer.key_value_projection.weight": "self_attn.compressed_indexer.key_value_projection.weight",
    "self_attention.compressed_indexer.key_gate_projection.weight": "self_attn.compressed_indexer.key_gate_projection.weight",
    "self_attention.compressed_indexer.key_norm.weight": "self_attn.compressed_indexer.key_norm.weight",
    # MLP / LatentMoE
    "mlp.linear_fc2.weight": "mlp.down_proj.weight",
    "mlp.post_fc2_norm.weight": "mlp.post_fc2_norm.weight",
    "mlp.router.weight": "mlp.gate.weight",
    "mlp.router.expert_bias": "mlp.gate.e_score_correction_bias",
    "mlp.routed_expert_down_proj.weight": "mlp.routed_expert_down_proj.weight",
    "mlp.routed_expert_up_proj.weight": "mlp.routed_expert_up_proj.weight",
    "mlp.experts.gate_up_proj": "mlp.experts.gate_up_proj",
    "mlp.experts.down_proj": "mlp.experts.down_proj",
    "mlp.shared_experts.linear_fc2.weight": "mlp.shared_experts.down_proj.weight",
    "mlp.combine_output_norm.weight": "mlp.combine_output_norm.weight",
}


def convert_hy_v4_flash_to_hf(args, name: str, param):
    if name in _DIRECT_TO_HF:
        return [(_DIRECT_TO_HF[name], param)]

    match = re.match(r"module\.module\.decoder\.layers\.(\d+)\.(.+)", name)
    if match:
        layer_idx, rest = match.groups()
        prefix = f"model.layers.{layer_idx}"

        if rest in _LAYER_SIMPLE_TO_HF:
            return [(f"{prefix}.{_LAYER_SIMPLE_TO_HF[rest]}", param)]

        if rest == "mlp.linear_fc1.weight":
            gate_w, up_w = param.chunk(2, dim=0)
            return [
                (f"{prefix}.mlp.gate_proj.weight", gate_w),
                (f"{prefix}.mlp.up_proj.weight", up_w),
            ]

        if rest == "mlp.shared_experts.linear_fc1.weight":
            gate_w, up_w = param.chunk(2, dim=0)
            return [
                (f"{prefix}.mlp.shared_experts.gate_proj.weight", gate_w),
                (f"{prefix}.mlp.shared_experts.up_proj.weight", up_w),
            ]

        # Engram parameters live under self_attention_hyper_connection.engram_layer.*
        if rest.startswith("self_attention_hyper_connection.engram_layer."):
            engram_rest = rest.removeprefix("self_attention_hyper_connection.")
            if getattr(args, "hy4_flash_freeze_engram", True) and engram_rest == "engram_layer.multi_head_embedding.embedding.weight":
                return []
            return [(f"{prefix}.{engram_rest}", param)]

    raise ValueError(f"Unknown HY4-Flash parameter name: {name}")
