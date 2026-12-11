from collections import defaultdict
from contextlib import contextmanager
import copy
import os

import torch
from megatron.core.transformer.enums import AttnBackend
from safetensors import safe_open

from mbridge.core import register_model
from mbridge.core.safetensor_io import SafeTensorIO
from mbridge.models import DeepseekV3Bridge


def _dpsk_hf_to_dmodel_native_name(name: str) -> str:
    """Translate canonical DPSK HF names (``model.layers.*``) to DModel native names (``layers.*``)."""
    if name.startswith("model.embed_tokens."):
        return "embed." + name.removeprefix("model.embed_tokens.")
    if name.startswith("lm_head."):
        return "head." + name.removeprefix("lm_head.")
    if name == "model.norm.weight":
        return "norm.weight"
    if name.startswith("model.hc_head_"):
        return name.removeprefix("model.")
    if name.startswith("model.layers."):
        name = name.removeprefix("model.")
    name = name.replace(".self_attn.", ".attn.")
    name = name.replace(".mlp.", ".ffn.")
    name = name.replace(".input_layernorm.", ".attn_norm.")
    name = name.replace(".post_attention_layernorm.", ".ffn_norm.")
    name = name.replace(".topk.tid2eid", ".gate.tid2eid")
    name = name.replace(".gate.e_score_correction_bias", ".gate.bias")
    name = name.replace(".gate_proj.", ".w1.")
    name = name.replace(".down_proj.", ".w2.")
    name = name.replace(".up_proj.", ".w3.")
    return name


@contextmanager
def _temporary_default_dtype(dtype: torch.dtype):
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev_dtype)


class DeepseekV4SafeTensorIO(SafeTensorIO):
    """SafeTensorIO supporting both DPSK HF (``model.layers.*``) and DModel native (``layers.*``) keys."""

    def _resolve_disk_name(self, hf_name: str, available: set[str] | dict) -> str:
        if hf_name in available:
            return hf_name
        alt = _dpsk_hf_to_dmodel_native_name(hf_name)
        if alt in available:
            return alt
        return hf_name

    def _mapping_weight_names_old2new(self, hf_weight_names: list[str]) -> tuple[list[str], dict[str, str]]:
        if not self.index:
            return super()._mapping_weight_names_old2new(hf_weight_names)
        disk_names = []
        disk_to_canonical = {}
        for canonical in hf_weight_names:
            disk = self._resolve_disk_name(canonical, self.index)
            disk_names.append(disk)
            disk_to_canonical[disk] = canonical
        return disk_names, disk_to_canonical

    def load_some_hf_weight(self, hf_weight_names: list[str]) -> dict:
        if not torch.cuda.is_available():
            if self.index:
                return super().load_some_hf_weight(hf_weight_names)
            # Single-file or unindexed fallback on CPU with native-key resolution.
            from glob import glob

            ret = {}
            for safetensor_file in glob(os.path.join(self.hf_dir, "*.safetensors")):
                with safe_open(safetensor_file, framework="pt", device="cpu") as f:
                    keys = set(f.keys())
                    for canonical in hf_weight_names:
                        disk = self._resolve_disk_name(canonical, keys)
                        if disk in keys:
                            ret[canonical] = f.get_tensor(disk)
            missing = set(hf_weight_names) - set(ret.keys())
            if missing:
                raise ValueError(f"Weights {missing} not found in safetensors files in {self.hf_dir}")
            return ret

        from mbridge.models.ext.deepseek_v3.kernel import weight_dequant

        disk_names, disk_to_canonical = self._mapping_weight_names_old2new(hf_weight_names)
        weight_to_file_map = self.index
        assert weight_to_file_map, f"Safetensors index is empty in {self.hf_dir}"

        with _temporary_default_dtype(torch.bfloat16):
            ret = {}
            file_to_weight_map = defaultdict(list)
            for name in disk_names:
                file_to_weight_map[weight_to_file_map[name]].append(name)
            for filename, weight_names in file_to_weight_map.items():
                safetensor_file = os.path.join(self.hf_dir, filename)
                with safe_open(safetensor_file, framework="pt", device="cuda") as f:
                    for name in weight_names:
                        weight = f.get_tensor(name)
                        scale_inv_name = f"{name}_scale_inv"
                        if weight.element_size() == 1 and scale_inv_name in weight_to_file_map:
                            if weight_to_file_map[scale_inv_name] == filename:
                                scale_inv = f.get_tensor(scale_inv_name)
                            else:
                                other = os.path.join(self.hf_dir, weight_to_file_map[scale_inv_name])
                                with safe_open(other, framework="pt", device="cuda") as f2:
                                    scale_inv = f2.get_tensor(scale_inv_name)
                            weight = weight_dequant(weight, scale_inv)
                        ret[disk_to_canonical[name]] = weight
            return ret


@register_model(["deepseek_v4", "dmodel_deepseek_v4_flash"])
class DeepseekV4Bridge(DeepseekV3Bridge):
    _ATTENTION_MAPPING = DeepseekV3Bridge._ATTENTION_MAPPING.copy()

    _ATTENTION_MAPPING.pop("self_attention.linear_q_up_proj.layer_norm_weight", None)
    _ATTENTION_MAPPING.pop("self_attention.linear_kv_up_proj.layer_norm_weight", None)

    _ATTENTION_MAPPING.update(
        {
            "self_attention.linear_q_down_proj.weight": ["model.layers.{layer_number}.self_attn.wq_a.weight"],
            "self_attention.q_layernorm.weight": ["model.layers.{layer_number}.self_attn.q_norm.weight"],
            "self_attention.linear_q_up_proj.weight": ["model.layers.{layer_number}.self_attn.wq_b.weight"],
            "self_attention.linear_kv_proj.weight": ["model.layers.{layer_number}.self_attn.wkv.weight"],
            "self_attention.kv_layernorm.weight": ["model.layers.{layer_number}.self_attn.kv_norm.weight"],
            "self_attention.linear_o_group_proj": ["model.layers.{layer_number}.self_attn.wo_a.weight"],
            "self_attention.linear_proj.weight": ["model.layers.{layer_number}.self_attn.wo_b.weight"],
            "self_attention.core_attention.attn_sink": ["model.layers.{layer_number}.self_attn.attn_sink"],
            "self_attention.core_attention.compressor.ape": ["model.layers.{layer_number}.self_attn.compressor.ape"],
            "self_attention.core_attention.compressor.linear_wkv.weight": [
                "model.layers.{layer_number}.self_attn.compressor.wkv.weight"
            ],
            "self_attention.core_attention.compressor.linear_wgate.weight": [
                "model.layers.{layer_number}.self_attn.compressor.wgate.weight"
            ],
            "self_attention.core_attention.compressor.norm.weight": [
                "model.layers.{layer_number}.self_attn.compressor.norm.weight"
            ],
            "self_attention.core_attention.indexer.linear_wq_b.weight": [
                "model.layers.{layer_number}.self_attn.indexer.wq_b.weight"
            ],
            "self_attention.core_attention.indexer.linear_wk.weight": [
                "model.layers.{layer_number}.self_attn.indexer.wk.weight"
            ],
            "self_attention.core_attention.indexer.k_norm.weight": [
                "model.layers.{layer_number}.self_attn.indexer.k_norm.weight"
            ],
            "self_attention.core_attention.indexer.k_norm.bias": [
                "model.layers.{layer_number}.self_attn.indexer.k_norm.bias"
            ],
            "self_attention.core_attention.indexer.linear_weights_proj.weight": [
                "model.layers.{layer_number}.self_attn.indexer.weights_proj.weight"
            ],
            "self_attention.core_attention.indexer.compressor.ape": [
                "model.layers.{layer_number}.self_attn.indexer.compressor.ape"
            ],
            "self_attention.core_attention.indexer.compressor.linear_wkv.weight": [
                "model.layers.{layer_number}.self_attn.indexer.compressor.wkv.weight"
            ],
            "self_attention.core_attention.indexer.compressor.linear_wgate.weight": [
                "model.layers.{layer_number}.self_attn.indexer.compressor.wgate.weight"
            ],
            "self_attention.core_attention.indexer.compressor.norm.weight": [
                "model.layers.{layer_number}.self_attn.indexer.compressor.norm.weight"
            ],
        }
    )

    # The HF checkpoint keeps the alphas packed as one hc_*_scale tensor, ordered
    # [pre, post, res] for mHC or [pre, post] for identity-residual HC (iHC / N266).
    _OTHER_MAPPING = {
        "self_attention_hyper_connection.mapping_proj.weight": ["model.layers.{layer_number}.hc_attn_fn"],
        "self_attention_hyper_connection.bias": ["model.layers.{layer_number}.hc_attn_base"],
        "self_attention_hyper_connection.alpha_pre": ["model.layers.{layer_number}.hc_attn_scale"],
        "self_attention_hyper_connection.alpha_post": ["model.layers.{layer_number}.hc_attn_scale"],
        "self_attention_hyper_connection.alpha_res": ["model.layers.{layer_number}.hc_attn_scale"],
        "mlp_hyper_connection.mapping_proj.weight": ["model.layers.{layer_number}.hc_ffn_fn"],
        "mlp_hyper_connection.bias": ["model.layers.{layer_number}.hc_ffn_base"],
        "mlp_hyper_connection.alpha_pre": ["model.layers.{layer_number}.hc_ffn_scale"],
        "mlp_hyper_connection.alpha_post": ["model.layers.{layer_number}.hc_ffn_scale"],
        "mlp_hyper_connection.alpha_res": ["model.layers.{layer_number}.hc_ffn_scale"],
    }

    _MLP_MAPPING = DeepseekV3Bridge._MLP_MAPPING.copy()
    _MLP_MAPPING.update(
        {
            "mlp.router.tid2eid": ["model.layers.{layer_number}.mlp.topk.tid2eid"],
        }
    )

    _DIRECT_MAPPING = DeepseekV3Bridge._DIRECT_MAPPING.copy()
    _DIRECT_MAPPING.update(
        {
            "decoder.hc_head_fn": "model.hc_head_fn",
            "decoder.hc_head_base": "model.hc_head_base",
            "decoder.hc_head_scale": "model.hc_head_scale",
        }
    )

    def _get_safetensor_io(self, weights_path: str):
        if self.dtype == torch.bfloat16:
            return DeepseekV4SafeTensorIO(self._get_actual_hf_path(weights_path))
        raise NotImplementedError("only support bfloat16 for now")

    def _weight_name_mapping_mcore_to_hf(self, mcore_weights_name: str) -> list[str]:
        try:
            return super()._weight_name_mapping_mcore_to_hf(mcore_weights_name)
        except NotImplementedError:
            return self._weight_name_mapping_other(mcore_weights_name)

    _ALPHA_SEGMENTS = {"alpha_pre": 0, "alpha_post": 1, "alpha_res": 2}

    def _weight_to_mcore_format(self, mcore_weights_name: str, hf_weights: list[torch.Tensor]) -> torch.Tensor:
        # The checkpoint packs the hyper-connection alphas as one [pre, post, res] (mHC)
        # or [pre, post] (iHC) tensor; the model stores one parameter per segment.
        for suffix, segment in self._ALPHA_SEGMENTS.items():
            if mcore_weights_name.endswith(suffix):
                return hf_weights[0].reshape(-1)[segment : segment + 1].float()

        # V4 keeps several params in fp32 (attn_sink, compressor.ape, and the
        # hyper-connection hc_* params, all marked _keep_fp32). The base bridge
        # downcasts every loaded weight to self.dtype (bf16), which would silently
        # round these to bf16 before they reach the fp32 mcore params. Run the base
        # reshaping but skip the dtype downcast for fp32-source weights.
        if len(hf_weights) == 1 and hf_weights[0].dtype == torch.float32:
            saved_dtype = getattr(self, "dtype", None)
            self.dtype = None
            try:
                return super()._weight_to_mcore_format(mcore_weights_name, hf_weights)
            finally:
                self.dtype = saved_dtype
        return super()._weight_to_mcore_format(mcore_weights_name, hf_weights)

    def _normalized_hf_config(self):
        hf_cfg = copy.copy(self.hf_config)
        head_dim = getattr(hf_cfg, "head_dim", 512)
        qk_rope = getattr(hf_cfg, "qk_rope_head_dim", 64)
        for attr, default in (
            ("kv_lora_rank", head_dim),
            ("qk_nope_head_dim", head_dim - qk_rope),
            ("v_head_dim", head_dim),
            ("first_k_dense_replace", getattr(hf_cfg, "n_dense_layers", 0)),
        ):
            if getattr(hf_cfg, attr, None) is None:
                setattr(hf_cfg, attr, default)

        rope_scaling = getattr(hf_cfg, "rope_parameters", None) or getattr(hf_cfg, "rope_scaling", None)
        if isinstance(rope_scaling, dict):
            if isinstance(rope_scaling.get("main"), dict) and "rope_theta" in rope_scaling["main"]:
                hf_cfg.rope_theta = float(rope_scaling["main"]["rope_theta"])
            elif "rope_theta" in rope_scaling:
                hf_cfg.rope_theta = float(rope_scaling["rope_theta"])
            if isinstance(rope_scaling.get("compress"), dict):
                comp = dict(rope_scaling["compress"])
                comp.setdefault("type", comp.get("rope_type", "yarn"))
                hf_cfg.__dict__["rope_scaling"] = comp
                hf_cfg.__dict__["rope_parameters"] = comp
        return hf_cfg

    def _build_config(self):
        orig_hf_config = self.hf_config
        self.hf_config = self._normalized_hf_config()
        try:
            config = super()._build_config()
        finally:
            self.hf_config = orig_hf_config

        config.attention_backend = AttnBackend.auto
        config.moe_router_score_function = self.hf_config.scoring_func
        if config.moe_router_score_function == "softmax":
            config.moe_router_pre_softmax = True

        config.experimental_attention_variant = "dsv4"
        config.dsa_indexer_n_heads = getattr(self.hf_config, "index_n_heads", 64)
        config.dsa_indexer_head_dim = getattr(self.hf_config, "index_head_dim", 128)
        config.dsa_indexer_topk = getattr(self.hf_config, "index_topk", 512)

        config.num_residual_streams = getattr(self.hf_config, "hc_mult", 4)
        config.mhc_sinkhorn_iterations = getattr(self.hf_config, "hc_sinkhorn_iters", 20)
        if getattr(self.hf_config, "hc_eps", None) is not None:
            config.hc_eps = float(self.hf_config.hc_eps)
        if hasattr(config, "hyper_connection_residual_mode"):
            config.hyper_connection_residual_mode = (
                "identity" if getattr(self.hf_config, "hc_residual_mode", None) == "identity" else "sinkhorn"
            )

        config.csa_compress_ratios = getattr(self.hf_config, "compress_ratios", None)
        config.csa_compress_rotary_base = getattr(self.hf_config, "compress_rope_theta", 160000)

        swiglu_limit = getattr(self.hf_config, "swiglu_limit", 0.0)
        if swiglu_limit > 0:
            config.bias_activation_fusion = False
            config.activation_func_clamp_value = swiglu_limit

        config.o_groups = getattr(self.hf_config, "o_groups", 8)
        config.o_lora_rank = getattr(self.hf_config, "o_lora_rank", 1024)
        config.moe_n_hash_layers = getattr(
            self.hf_config, "n_hash_layers", getattr(self.hf_config, "num_hash_layers", 3)
        )
        config.csa_window_size = getattr(
            self.hf_config, "window_size", getattr(self.hf_config, "sliding_window", 128)
        )

        return config

    def _get_gptmodel_args(self) -> dict:
        orig_hf_config = self.hf_config
        self.hf_config = self._normalized_hf_config()
        try:
            return super()._get_gptmodel_args()
        finally:
            self.hf_config = orig_hf_config
