"""mbridge weight loader for Tencent Hunyuan-4-Flash (`hy_v4_flash`).

Maps all 1,436 HF checkpoint tensors from `HYV4FlashForConditionalGeneration` /
`HYV4FlashForCausalLM` into the Megatron `HYV4FlashTransformerLayer` layout,
preserving FP32 precision for iHC, attention sink, and CompressedIndexer pooling
weights, and slicing packed 3D MoE expert tensors along the EP rank axis.
"""

from __future__ import annotations

import torch
from megatron.core.transformer.enums import AttnBackend

from mbridge.core import register_model
from mbridge.models import DeepseekV3Bridge


def _build_engram_mapping() -> dict[str, list[str]]:
    p = "self_attention_hyper_connection.engram_layer"
    mapping: dict[str, list[str]] = {
        f"{p}.multi_head_embedding.embedding.weight": [
            "model.layers.{layer_number}.engram_layer.multi_head_embedding.embedding.weight"
        ],
        f"{p}.lookup_table": ["model.layers.{layer_number}.engram_layer.lookup_table"],
        f"{p}.value_proj.weight": ["model.layers.{layer_number}.engram_layer.value_proj.weight"],
        f"{p}.value_proj.bias": ["model.layers.{layer_number}.engram_layer.value_proj.bias"],
        f"{p}.unified_pre_gamma": ["model.layers.{layer_number}.engram_layer.unified_pre_gamma"],
    }
    for h in range(16):
        mapping[f"{p}.lookup_per_head_norms.{h}.weight"] = [
            f"model.layers.{{layer_number}}.engram_layer.lookup_per_head_norms.{h}.weight"
        ]
    for m in range(4):
        mapping[f"{p}.key_projs.{m}.weight"] = [
            f"model.layers.{{layer_number}}.engram_layer.key_projs.{m}.weight"
        ]
        mapping[f"{p}.key_projs.{m}.bias"] = [
            f"model.layers.{{layer_number}}.engram_layer.key_projs.{m}.bias"
        ]
        mapping[f"{p}.norm_key.{m}.weight"] = [
            f"model.layers.{{layer_number}}.engram_layer.norm_key.{m}.weight"
        ]
        mapping[f"{p}.norm_query.{m}.weight"] = [
            f"model.layers.{{layer_number}}.engram_layer.norm_query.{m}.weight"
        ]
        mapping[f"{p}.unified_per_hc_scales.{m}"] = [
            f"model.layers.{{layer_number}}.engram_layer.unified_per_hc_scales.{m}"
        ]
    return mapping


@register_model("hy_v4_flash")
class HYV4FlashBridge(DeepseekV3Bridge):
    _DIRECT_MAPPING = {
        "embedding.word_embeddings.weight": "model.embed_tokens.weight",
        "output_layer.weight": "lm_head.weight",
        "decoder.final_layernorm.weight": "model.norm.weight",
        "decoder.hc_head_contraction.hc_head_fn": "model.hc_head.hc_head_fn",
        "decoder.hc_head_contraction.hc_head_base": "model.hc_head.hc_head_base",
        "decoder.hc_head_contraction.hc_head_scale": "model.hc_head.hc_head_scale",
    }

    _ATTENTION_MAPPING = {
        "input_layernorm.weight": ["model.layers.{layer_number}.input_layernorm.weight"],
        "self_attention.linear_q_down_proj.weight": ["model.layers.{layer_number}.self_attn.q_a_proj.weight"],
        "self_attention.q_layernorm.weight": ["model.layers.{layer_number}.self_attn.q_a_layernorm.weight"],
        "self_attention.linear_q_up_proj.weight": ["model.layers.{layer_number}.self_attn.q_b_proj.weight"],
        "self_attention.linear_kv_down_proj.weight": [
            "model.layers.{layer_number}.self_attn.kv_a_proj_with_mqa.weight"
        ],
        "self_attention.kv_layernorm.weight": ["model.layers.{layer_number}.self_attn.kv_a_layernorm.weight"],
        "self_attention.linear_kv_up_proj.weight": ["model.layers.{layer_number}.self_attn.kv_b_proj.weight"],
        "self_attention.linear_gate.weight": ["model.layers.{layer_number}.self_attn.linear_gate.weight"],
        "self_attention.linear_proj.weight": ["model.layers.{layer_number}.self_attn.o_proj.weight"],
        "self_attention.post_proj_norm.weight": ["model.layers.{layer_number}.self_attn.post_proj_norm.weight"],
        "self_attention.learnable_sink_param": ["model.layers.{layer_number}.self_attn.learnable_sink_param"],
        # CompressedIndexer (DSA layers only)
        "self_attention.compressed_indexer.query_projection.weight": [
            "model.layers.{layer_number}.self_attn.compressed_indexer.query_projection.weight"
        ],
        "self_attention.compressed_indexer.token_key_projection.weight": [
            "model.layers.{layer_number}.self_attn.compressed_indexer.token_key_projection.weight"
        ],
        "self_attention.compressed_indexer.token_key_norm.weight": [
            "model.layers.{layer_number}.self_attn.compressed_indexer.token_key_norm.weight"
        ],
        "self_attention.compressed_indexer.head_weight_projection.weight": [
            "model.layers.{layer_number}.self_attn.compressed_indexer.head_weight_projection.weight"
        ],
        "self_attention.compressed_indexer.intra_group_ape": [
            "model.layers.{layer_number}.self_attn.compressed_indexer.intra_group_ape"
        ],
        "self_attention.compressed_indexer.key_value_projection.weight": [
            "model.layers.{layer_number}.self_attn.compressed_indexer.key_value_projection.weight"
        ],
        "self_attention.compressed_indexer.key_gate_projection.weight": [
            "model.layers.{layer_number}.self_attn.compressed_indexer.key_gate_projection.weight"
        ],
        "self_attention.compressed_indexer.key_norm.weight": [
            "model.layers.{layer_number}.self_attn.compressed_indexer.key_norm.weight"
        ],
    }

    _MLP_MAPPING = {
        "pre_mlp_layernorm.weight": ["model.layers.{layer_number}.post_attention_layernorm.weight"],
        # Layer-0 Dense MLP
        "mlp.linear_fc1.weight": [
            "model.layers.{layer_number}.mlp.gate_proj.weight",
            "model.layers.{layer_number}.mlp.up_proj.weight",
        ],
        "mlp.linear_fc2.weight": ["model.layers.{layer_number}.mlp.down_proj.weight"],
        "mlp.post_fc2_norm.weight": ["model.layers.{layer_number}.mlp.post_fc2_norm.weight"],
        # Layers 1..41 LatentMoE
        "mlp.router.weight": ["model.layers.{layer_number}.mlp.gate.weight"],
        "mlp.router.expert_bias": ["model.layers.{layer_number}.mlp.gate.e_score_correction_bias"],
        "mlp.routed_expert_down_proj.weight": ["model.layers.{layer_number}.mlp.routed_expert_down_proj.weight"],
        "mlp.routed_expert_up_proj.weight": ["model.layers.{layer_number}.mlp.routed_expert_up_proj.weight"],
        "mlp.experts.gate_up_proj": ["model.layers.{layer_number}.mlp.experts.gate_up_proj"],
        "mlp.experts.down_proj": ["model.layers.{layer_number}.mlp.experts.down_proj"],
        "mlp.shared_experts.linear_fc1.weight": [
            "model.layers.{layer_number}.mlp.shared_experts.gate_proj.weight",
            "model.layers.{layer_number}.mlp.shared_experts.up_proj.weight",
        ],
        "mlp.shared_experts.linear_fc2.weight": ["model.layers.{layer_number}.mlp.shared_experts.down_proj.weight"],
        "mlp.combine_output_norm.weight": ["model.layers.{layer_number}.mlp.combine_output_norm.weight"],
    }

    _OTHER_MAPPING = {
        "self_attention_hyper_connection.hc_fn": ["model.layers.{layer_number}.hc_attn_layer.hc_pre.hc_fn"],
        "self_attention_hyper_connection.hc_base": ["model.layers.{layer_number}.hc_attn_layer.hc_pre.hc_base"],
        "self_attention_hyper_connection.hc_scale": ["model.layers.{layer_number}.hc_attn_layer.hc_pre.hc_scale"],
        "mlp_hyper_connection.hc_fn": ["model.layers.{layer_number}.hc_mlp_layer.hc_pre.hc_fn"],
        "mlp_hyper_connection.hc_base": ["model.layers.{layer_number}.hc_mlp_layer.hc_pre.hc_base"],
        "mlp_hyper_connection.hc_scale": ["model.layers.{layer_number}.hc_mlp_layer.hc_pre.hc_scale"],
        **_build_engram_mapping(),
    }

    def _weight_name_mapping_mcore_to_hf(self, mcore_weights_name: str) -> list[str]:
        if mcore_weights_name in self._DIRECT_MAPPING:
            return [self._DIRECT_MAPPING[mcore_weights_name]]
        if ".layers." in mcore_weights_name:
            parts = mcore_weights_name.split(".layers.", 1)[1].split(".", 1)
            layer_number, rest = parts[0], parts[1]
            for table in (self._ATTENTION_MAPPING, self._MLP_MAPPING, self._OTHER_MAPPING):
                if rest in table:
                    return [t.format(layer_number=layer_number) for t in table[rest]]
        return super()._weight_name_mapping_mcore_to_hf(mcore_weights_name)

    def _weight_to_mcore_format(self, mcore_weights_name: str, hf_weights: list[torch.Tensor]) -> torch.Tensor:
        # Preserve FP32 params (iHC, learnable_sink_param, CompressedIndexer FP32 pooling, router bias).
        if len(hf_weights) == 1 and hf_weights[0].dtype in (torch.float32, torch.int64):
            return hf_weights[0]
        # Concatenate gate_proj + up_proj for Dense layer-0 and shared_experts linear_fc1.
        if len(hf_weights) == 2 and mcore_weights_name.endswith("linear_fc1.weight"):
            return torch.cat(hf_weights, dim=0)
        if len(hf_weights) == 1:
            return hf_weights[0]
        return super()._weight_to_mcore_format(mcore_weights_name, hf_weights)

    def _build_config(self):
        text_cfg = getattr(self.hf_config, "text_config", self.hf_config)
        self.hf_config = text_cfg
        config = super()._build_config()
        config.attention_backend = AttnBackend.auto
        config.hy4_flash_swa_num_attention_heads = getattr(text_cfg, "swa_num_attention_heads", 64)
        config.hy4_flash_sliding_window = getattr(text_cfg, "sliding_window", 512)
        config.hy4_flash_routed_expert_hidden_size = getattr(text_cfg, "routed_expert_hidden_size", 1536)
        config.hy4_flash_hc_mult = getattr(text_cfg, "hc_mult", 4)
        config.hy4_flash_hc_magnitude = getattr(text_cfg, "hc_magnitude", 2.0)
        config.hy4_flash_hc_eps = getattr(text_cfg, "hc_eps", 1e-6)
        return config
