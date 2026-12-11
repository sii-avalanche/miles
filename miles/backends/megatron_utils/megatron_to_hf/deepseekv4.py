import json
import os
import re

import torch


_PENDING_ALPHAS: dict[str, dict[str, torch.Tensor]] = {}
_IDENTITY_HC_CACHE: dict[tuple[int, str | None], bool] = {}


def reset_deepseekv4_conversion_state() -> None:
    """Clear buffered hyper-connection alpha segments and cached config state."""
    _PENDING_ALPHAS.clear()
    _IDENTITY_HC_CACHE.clear()


def assert_deepseekv4_conversion_complete() -> None:
    """Assert no partial hyper-connection alpha segments remain buffered after a full export."""
    assert not _PENDING_ALPHAS, (
        "Incomplete DeepSeek-V4 hyper-connection alpha parameters at end of export: "
        f"{ {k: sorted(v.keys()) for k, v in _PENDING_ALPHAS.items()} }"
    )


def _is_identity_hc(args) -> bool:
    for attr in ("hyper_connection_residual_mode", "hc_residual_mode"):
        mode = getattr(args, attr, None)
        if mode is not None:
            return mode == "identity"
    hf_config = getattr(args, "hf_config", None)
    if hf_config is not None and getattr(hf_config, "hc_residual_mode", None) is not None:
        return hf_config.hc_residual_mode == "identity"
    hf_ckpt = getattr(args, "hf_checkpoint", None)
    cache_key = (id(args), hf_ckpt if isinstance(hf_ckpt, str) else None)
    cached = _IDENTITY_HC_CACHE.get(cache_key)
    if cached is not None:
        return cached
    result = False
    if isinstance(hf_ckpt, str) and os.path.isfile(os.path.join(hf_ckpt, "config.json")):
        with open(os.path.join(hf_ckpt, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        result = (cfg.get("hc_residual_mode") or cfg.get("hyper_connection_residual_mode")) == "identity"
    _IDENTITY_HC_CACHE[cache_key] = result
    return result


def _packed_alphas(name: str, param, *, identity_hc: bool = False):
    """Pack a hyper-connection site's alphas the way the checkpoint stores them.

    Megatron keeps alpha_pre / alpha_post (/ alpha_res for mHC) as separate scalars,
    one per bias segment; the checkpoint carries them as one [pre, post, res] tensor
    for mHC or [pre, post] tensor for identity-residual HC (iHC / N266). The pieces
    may arrive in any order across weight-sync buckets, so stash them and emit the
    packed tensor once the site is complete.
    """
    expected_segs = ("pre", "post") if identity_hc else ("pre", "post", "res")
    prefix, seg = name.rsplit(".alpha_", 1)
    slots = _PENDING_ALPHAS.setdefault(prefix, {})
    slots[seg] = param.reshape(1)
    if len(slots) < len(expected_segs):
        return None
    del _PENDING_ALPHAS[prefix]
    return torch.cat([slots[s] for s in expected_segs])


def convert_deepseekv4_to_hf(args, name, param):
    if name == "module.module.embedding.word_embeddings.weight":
        return [("model.embed_tokens.weight", param)]
    if name == "module.module.output_layer.weight":
        return [("lm_head.weight", param)]
    if name == "module.module.decoder.final_layernorm.weight":
        return [("model.norm.weight", param)]

    if name == "module.module.decoder.hc_head_fn":
        return [("model.hc_head_fn", param)]
    if name == "module.module.decoder.hc_head_base":
        return [("model.hc_head_base", param)]
    if name == "module.module.decoder.hc_head_scale":
        return [("model.hc_head_scale", param)]

    decoder_layers_pattern = r"module\.module\.decoder\.layers\.(\d+)\.(.+)"
    match = re.match(decoder_layers_pattern, name)
    if match:
        layer_idx, rest = match.groups()

        identity_hc = _is_identity_hc(args)

        if rest == "self_attention_hyper_connection.mapping_proj.weight":
            return [(f"model.layers.{layer_idx}.hc_attn_fn", param)]
        elif rest == "self_attention_hyper_connection.bias":
            return [(f"model.layers.{layer_idx}.hc_attn_base", param)]
        elif rest == "self_attention_hyper_connection.scale":
            return [(f"model.layers.{layer_idx}.hc_attn_scale", param)]
        elif rest.startswith("self_attention_hyper_connection.alpha_"):
            packed = _packed_alphas(name, param, identity_hc=identity_hc)
            return [] if packed is None else [(f"model.layers.{layer_idx}.hc_attn_scale", packed)]
        elif rest == "mlp_hyper_connection.mapping_proj.weight":
            return [(f"model.layers.{layer_idx}.hc_ffn_fn", param)]
        elif rest == "mlp_hyper_connection.bias":
            return [(f"model.layers.{layer_idx}.hc_ffn_base", param)]
        elif rest == "mlp_hyper_connection.scale":
            return [(f"model.layers.{layer_idx}.hc_ffn_scale", param)]
        elif rest.startswith("mlp_hyper_connection.alpha_"):
            packed = _packed_alphas(name, param, identity_hc=identity_hc)
            return [] if packed is None else [(f"model.layers.{layer_idx}.hc_ffn_scale", packed)]

        expert_pattern = r"mlp.experts\.(.+)\.weight(\d+)"
        match = re.match(expert_pattern, rest)
        if match:
            rest, expert_idx = match.groups()
            if rest == "linear_fc1":
                gate_weight, up_weight = param.chunk(2, dim=0)
                return [
                    (f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.gate_proj.weight", gate_weight),
                    (f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.up_proj.weight", up_weight),
                ]
            elif rest == "linear_fc2":
                return [(f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.down_proj.weight", param)]
            else:
                raise ValueError(f"Unknown expert parameter name: {name}")

        shared_expert_pattern = r"mlp.shared_experts\.(.+)"
        match = re.match(shared_expert_pattern, rest)
        if match:
            rest = match.groups()[0]
            if rest == "linear_fc1.weight":
                gate_weight, up_weight = param.chunk(2, dim=0)
                return [
                    (f"model.layers.{layer_idx}.mlp.shared_experts.gate_proj.weight", gate_weight),
                    (f"model.layers.{layer_idx}.mlp.shared_experts.up_proj.weight", up_weight),
                ]
            elif rest == "linear_fc2.weight":
                return [(f"model.layers.{layer_idx}.mlp.shared_experts.down_proj.weight", param)]
            else:
                raise ValueError(f"Unknown shared expert parameter name: {name}")

        if rest == "self_attention.linear_q_down_proj.weight":
            return [(f"model.layers.{layer_idx}.self_attn.wq_a.weight", param)]
        elif rest == "self_attention.q_layernorm.weight":
            return [(f"model.layers.{layer_idx}.self_attn.q_norm.weight", param)]
        elif rest == "self_attention.linear_q_up_proj.weight":
            return [(f"model.layers.{layer_idx}.self_attn.wq_b.weight", param)]
        elif rest == "self_attention.linear_kv_proj.weight":
            return [(f"model.layers.{layer_idx}.self_attn.wkv.weight", param)]
        elif rest == "self_attention.kv_layernorm.weight":
            return [(f"model.layers.{layer_idx}.self_attn.kv_norm.weight", param)]
        elif rest == "self_attention.linear_o_group_proj":
            return [(f"model.layers.{layer_idx}.self_attn.wo_a.weight", param)]
        elif rest == "self_attention.linear_proj.weight":
            return [(f"model.layers.{layer_idx}.self_attn.wo_b.weight", param)]
        elif rest == "self_attention.core_attention.attn_sink":
            return [(f"model.layers.{layer_idx}.self_attn.attn_sink", param)]

        elif rest == "self_attention.core_attention.compressor.ape":
            return [(f"model.layers.{layer_idx}.self_attn.compressor.ape", param)]
        elif rest == "self_attention.core_attention.compressor.linear_wkv.weight":
            return [(f"model.layers.{layer_idx}.self_attn.compressor.wkv.weight", param)]
        elif rest == "self_attention.core_attention.compressor.linear_wgate.weight":
            return [(f"model.layers.{layer_idx}.self_attn.compressor.wgate.weight", param)]
        elif rest == "self_attention.core_attention.compressor.norm.weight":
            return [(f"model.layers.{layer_idx}.self_attn.compressor.norm.weight", param)]

        elif rest == "self_attention.core_attention.indexer.linear_wq_b.weight":
            return [(f"model.layers.{layer_idx}.self_attn.indexer.wq_b.weight", param)]
        elif rest == "self_attention.core_attention.indexer.linear_wk.weight":
            return [(f"model.layers.{layer_idx}.self_attn.indexer.wk.weight", param)]
        elif rest == "self_attention.core_attention.indexer.k_norm.weight":
            return [(f"model.layers.{layer_idx}.self_attn.indexer.k_norm.weight", param)]
        elif rest == "self_attention.core_attention.indexer.k_norm.bias":
            return [(f"model.layers.{layer_idx}.self_attn.indexer.k_norm.bias", param)]
        elif rest == "self_attention.core_attention.indexer.linear_weights_proj.weight":
            return [(f"model.layers.{layer_idx}.self_attn.indexer.weights_proj.weight", param)]

        elif rest == "self_attention.core_attention.indexer.compressor.ape":
            return [(f"model.layers.{layer_idx}.self_attn.indexer.compressor.ape", param)]
        elif rest == "self_attention.core_attention.indexer.compressor.linear_wkv.weight":
            return [(f"model.layers.{layer_idx}.self_attn.indexer.compressor.wkv.weight", param)]
        elif rest == "self_attention.core_attention.indexer.compressor.linear_wgate.weight":
            return [(f"model.layers.{layer_idx}.self_attn.indexer.compressor.wgate.weight", param)]
        elif rest == "self_attention.core_attention.indexer.compressor.norm.weight":
            return [(f"model.layers.{layer_idx}.self_attn.indexer.compressor.norm.weight", param)]

        elif rest in (
            "input_layernorm.weight",
            "self_attention.linear_qkv.layer_norm_weight",
            "self_attention.linear_q_down_proj.layer_norm_weight",
        ):
            return [(f"model.layers.{layer_idx}.input_layernorm.weight", param)]
        elif rest in ("pre_mlp_layernorm.weight", "mlp.linear_fc1.layer_norm_weight"):
            return [(f"model.layers.{layer_idx}.post_attention_layernorm.weight", param)]

        elif rest == "mlp.router.weight":
            return [(f"model.layers.{layer_idx}.mlp.gate.weight", param)]
        elif rest == "mlp.router.expert_bias":
            return [(f"model.layers.{layer_idx}.mlp.gate.e_score_correction_bias", param)]
        elif rest == "mlp.router.tid2eid":
            return [(f"model.layers.{layer_idx}.mlp.topk.tid2eid", param)]

        elif rest == "mlp.linear_fc1.weight":
            gate_weight, up_weight = param.chunk(2, dim=0)
            return [
                (f"model.layers.{layer_idx}.mlp.gate_proj.weight", gate_weight),
                (f"model.layers.{layer_idx}.mlp.up_proj.weight", up_weight),
            ]
        elif rest == "mlp.linear_fc2.weight":
            return [(f"model.layers.{layer_idx}.mlp.down_proj.weight", param)]

    raise ValueError(f"Unknown parameter name: {name}")
