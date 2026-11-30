"""Direct HF safetensors loader for HY4-Flash (`hy_v4_flash`) into Megatron `HYV4Flash` models.

Loads all 42 layers from `model.safetensors.index.json`:
- Slices packed 3D routed expert weights along the EP rank axis.
- Concatenates `gate_proj` + `up_proj` for Dense Layer-0 and shared experts `linear_fc1`.
- Keeps the 4 frozen Engram embedding tables (~31.7 GB each) as shared mmap'd CPU tensors
  (`engram_layer._cpu_embedding_table`) so they consume 0 GB GPU VRAM and share host pages
  across ranks on the same node.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

import torch
from megatron.core import mpu
from megatron.core.utils import unwrap_model
from safetensors import safe_open

logger = logging.getLogger(__name__)


_DIRECT_MAP: dict[str, list[str]] = {
    "embedding.word_embeddings.weight": ["model.embed_tokens.weight"],
    "output_layer.weight": ["lm_head.weight"],
    "decoder.final_layernorm.weight": ["model.norm.weight"],
    "decoder.hc_head_contraction.hc_head_fn": ["model.hc_head.hc_head_fn"],
    "decoder.hc_head_contraction.hc_head_base": ["model.hc_head.hc_head_base"],
    "decoder.hc_head_contraction.hc_head_scale": ["model.hc_head.hc_head_scale"],
}


def _layer_param_to_hf(layer_idx: int, rest: str) -> list[str] | None:
    p = f"model.layers.{layer_idx}"
    # Attention & norms
    attn_map = {
        "input_layernorm.weight": [f"{p}.input_layernorm.weight"],
        "self_attention.linear_q_down_proj.weight": [f"{p}.self_attn.q_a_proj.weight"],
        "self_attention.q_layernorm.weight": [f"{p}.self_attn.q_a_layernorm.weight"],
        "self_attention.linear_q_up_proj.weight": [f"{p}.self_attn.q_b_proj.weight"],
        "self_attention.linear_kv_down_proj.weight": [f"{p}.self_attn.kv_a_proj_with_mqa.weight"],
        "self_attention.kv_layernorm.weight": [f"{p}.self_attn.kv_a_layernorm.weight"],
        "self_attention.linear_kv_up_proj.weight": [f"{p}.self_attn.kv_b_proj.weight"],
        "self_attention.linear_gate.weight": [f"{p}.self_attn.linear_gate.weight"],
        "self_attention.linear_proj.weight": [f"{p}.self_attn.o_proj.weight"],
        "self_attention.post_proj_norm.weight": [f"{p}.self_attn.post_proj_norm.weight"],
        "self_attention.learnable_sink_param": [f"{p}.self_attn.learnable_sink_param"],
        # CompressedIndexer (DSA layers)
        "self_attention.compressed_indexer.query_projection.weight": [
            f"{p}.self_attn.compressed_indexer.query_projection.weight"
        ],
        "self_attention.compressed_indexer.token_key_projection.weight": [
            f"{p}.self_attn.compressed_indexer.token_key_projection.weight"
        ],
        "self_attention.compressed_indexer.token_key_norm.weight": [
            f"{p}.self_attn.compressed_indexer.token_key_norm.weight"
        ],
        "self_attention.compressed_indexer.head_weight_projection.weight": [
            f"{p}.self_attn.compressed_indexer.head_weight_projection.weight"
        ],
        "self_attention.compressed_indexer.intra_group_ape": [
            f"{p}.self_attn.compressed_indexer.intra_group_ape"
        ],
        "self_attention.compressed_indexer.key_value_projection.weight": [
            f"{p}.self_attn.compressed_indexer.key_value_projection.weight"
        ],
        "self_attention.compressed_indexer.key_gate_projection.weight": [
            f"{p}.self_attn.compressed_indexer.key_gate_projection.weight"
        ],
        "self_attention.compressed_indexer.key_norm.weight": [
            f"{p}.self_attn.compressed_indexer.key_norm.weight"
        ],
        # MLP / LatentMoE
        "pre_mlp_layernorm.weight": [f"{p}.post_attention_layernorm.weight"],
        "mlp.linear_fc1.weight": [f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight"],
        "mlp.linear_fc2.weight": [f"{p}.mlp.down_proj.weight"],
        "mlp.post_fc2_norm.weight": [f"{p}.mlp.post_fc2_norm.weight"],
        "mlp.router.weight": [f"{p}.mlp.gate.weight"],
        "mlp.router.expert_bias": [f"{p}.mlp.gate.e_score_correction_bias"],
        "mlp.routed_expert_down_proj.weight": [f"{p}.mlp.routed_expert_down_proj.weight"],
        "mlp.routed_expert_up_proj.weight": [f"{p}.mlp.routed_expert_up_proj.weight"],
        "mlp.experts.gate_up_proj": [f"{p}.mlp.experts.gate_up_proj"],
        "mlp.experts.down_proj": [f"{p}.mlp.experts.down_proj"],
        "mlp.shared_experts.linear_fc1.weight": [
            f"{p}.mlp.shared_experts.gate_proj.weight",
            f"{p}.mlp.shared_experts.up_proj.weight",
        ],
        "mlp.shared_experts.linear_fc2.weight": [f"{p}.mlp.shared_experts.down_proj.weight"],
        "mlp.combine_output_norm.weight": [f"{p}.mlp.combine_output_norm.weight"],
        # Hyper-connections
        "self_attention_hyper_connection.hc_fn": [f"{p}.hc_attn_layer.hc_pre.hc_fn"],
        "self_attention_hyper_connection.hc_base": [f"{p}.hc_attn_layer.hc_pre.hc_base"],
        "self_attention_hyper_connection.hc_scale": [f"{p}.hc_attn_layer.hc_pre.hc_scale"],
        "mlp_hyper_connection.hc_fn": [f"{p}.hc_mlp_layer.hc_pre.hc_fn"],
        "mlp_hyper_connection.hc_base": [f"{p}.hc_mlp_layer.hc_pre.hc_base"],
        "mlp_hyper_connection.hc_scale": [f"{p}.hc_mlp_layer.hc_pre.hc_scale"],
        # Engram fixed projections
        "self_attention_hyper_connection.engram_layer.value_proj.weight": [
            f"{p}.engram_layer.value_proj.weight"
        ],
        "self_attention_hyper_connection.engram_layer.value_proj.bias": [
            f"{p}.engram_layer.value_proj.bias"
        ],
        "self_attention_hyper_connection.engram_layer.unified_pre_gamma": [
            f"{p}.engram_layer.unified_pre_gamma"
        ],
        "self_attention_hyper_connection.engram_layer.lookup_table": [
            f"{p}.engram_layer.lookup_table"
        ],
        "self_attention_hyper_connection.engram_layer.multi_head_embedding.embedding.weight": [
            f"{p}.engram_layer.multi_head_embedding.embedding.weight"
        ],
    }
    if rest in attn_map:
        return attn_map[rest]

    # Engram ParameterList / ModuleList entries
    engram_prefix = "self_attention_hyper_connection.engram_layer."
    if rest.startswith(engram_prefix):
        sub = rest[len(engram_prefix) :]
        for list_name in ("lookup_per_head_norms", "norm_key", "norm_query"):
            if sub.startswith(f"{list_name}."):
                idx = sub.split(".", 1)[1]
                return [f"{p}.engram_layer.{list_name}.{idx}.weight"]
        if sub.startswith("unified_per_hc_scales."):
            idx = sub.split(".", 1)[1]
            return [f"{p}.engram_layer.unified_per_hc_scales.{idx}"]
        if sub.startswith("key_projs."):
            return [f"{p}.engram_layer.{sub}"]
    return None


def _resolve_hf_names(mcore_name: str) -> list[str] | None:
    if mcore_name in _DIRECT_MAP:
        return _DIRECT_MAP[mcore_name]
    if mcore_name.startswith("decoder.layers."):
        tail = mcore_name[len("decoder.layers.") :]
        layer_str, rest = tail.split(".", 1)
        return _layer_param_to_hf(int(layer_str), rest)
    return None


def load_hy_v4_flash_hf_weights(ddp_model, load_path: str) -> None:
    """Load HY4-Flash HF safetensors directly into Megatron `ddp_model`."""
    ckpt_dir = Path(load_path)
    index_path = ckpt_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Expected {index_path} in HY4-Flash HF checkpoint")
    weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]

    ep_size = mpu.get_expert_model_parallel_world_size()
    ep_rank = mpu.get_expert_model_parallel_rank()
    tp_size = mpu.get_tensor_model_parallel_world_size()
    if tp_size != 1:
        raise NotImplementedError(f"HY4-Flash direct HF loader currently requires TP=1, got TP={tp_size}")

    # Collect target (module_chunk, name, tensor_obj, is_buffer, hf_names) grouped by shard
    tasks: list[tuple[torch.nn.Module, str, torch.Tensor, bool, list[str]]] = []
    unmapped: list[str] = []
    for chunk in unwrap_model(ddp_model):
        for name, param in chunk.named_parameters():
            if "_extra_state" in name:
                continue
            hf_names = _resolve_hf_names(name)
            if hf_names is None:
                unmapped.append(name)
                continue
            tasks.append((chunk, name, param, False, hf_names))
        for name, buf in chunk.named_buffers():
            if "_extra_state" in name:
                continue
            hf_names = _resolve_hf_names(name)
            if hf_names is None:
                continue
            tasks.append((chunk, name, buf, True, hf_names))

    # Group single-shard tasks by shard file to minimize file opens
    shard_to_tasks: dict[str, list[tuple[torch.nn.Module, str, torch.Tensor, bool, list[str]]]] = defaultdict(list)
    multi_shard_tasks: list[tuple[torch.nn.Module, str, torch.Tensor, bool, list[str]]] = []
    missing_hf: list[str] = []

    for item in tasks:
        hf_names = item[4]
        shards = [weight_map.get(k) for k in hf_names]
        if any(s is None for s in shards):
            missing_hf.extend(k for k, s in zip(hf_names, shards) if s is None)
            continue
        if len(set(shards)) == 1:
            shard_to_tasks[shards[0]].append(item)
        else:
            multi_shard_tasks.append(item)

    loaded_count = 0

    def _assign(chunk: torch.nn.Module, name: str, target: torch.Tensor, is_buffer: bool, tensors: list[torch.Tensor]):
        nonlocal loaded_count
        # Engram giant embedding table: keep mmap'd on CPU (0 GB GPU VRAM)
        if name.endswith("engram_layer.multi_head_embedding.embedding.weight"):
            engram_mod_name = name[: -len(".multi_head_embedding.embedding.weight")]
            engram_mod = chunk.get_submodule(engram_mod_name)
            engram_mod._cpu_embedding_table = tensors[0]
            loaded_count += 1
            return

        # Engram lookup_table: dynamically resize buffer to match checkpoint length
        if name.endswith("engram_layer.lookup_table"):
            engram_mod_name = name[: -len(".lookup_table")]
            engram_mod = chunk.get_submodule(engram_mod_name)
            engram_mod.register_buffer(
                "lookup_table",
                tensors[0].to(device=target.device, dtype=torch.int64).contiguous(),
                persistent=True,
            )
            loaded_count += 1
            return

        if len(tensors) == 2 and name.endswith("linear_fc1.weight"):
            src = torch.cat(tensors, dim=0)
        elif len(tensors) == 1:
            src = tensors[0]
        else:
            raise ValueError(f"Unexpected tensor count {len(tensors)} for {name}")

        # EP-slice packed 3D routed expert weights
        if name.endswith(("mlp.experts.gate_up_proj", "mlp.experts.down_proj")) and ep_size > 1:
            total_experts = src.shape[0]
            per_rank = total_experts // ep_size
            start = ep_rank * per_rank
            src = src[start : start + per_rank]

        if tuple(src.shape) != tuple(target.shape):
            raise ValueError(f"Shape mismatch for {name}: checkpoint {tuple(src.shape)} vs model {tuple(target.shape)}")

        with torch.no_grad():
            target.copy_(src.to(device=target.device, dtype=target.dtype))
        loaded_count += 1

    # Load all single-shard parameters/buffers
    for shard_file, shard_tasks in shard_to_tasks.items():
        keep_open = False
        handle = safe_open(str(ckpt_dir / shard_file), framework="pt", device="cpu")
        try:
            for chunk, name, target, is_buffer, hf_names in shard_tasks:
                if name.endswith("engram_layer.multi_head_embedding.embedding.weight"):
                    engram_mod = chunk.get_submodule(name[: -len(".multi_head_embedding.embedding.weight")])
                    engram_mod._cpu_embedding_handle = handle
                    keep_open = True
                tensors = [handle.get_tensor(k) for k in hf_names]
                _assign(chunk, name, target, is_buffer, tensors)
        finally:
            if not keep_open:
                del handle

    # Load any multi-shard concatenated parameters (e.g. gate_proj & up_proj in different shards)
    for chunk, name, target, is_buffer, hf_names in multi_shard_tasks:
        tensors = []
        for k in hf_names:
            with safe_open(str(ckpt_dir / weight_map[k]), framework="pt", device="cpu") as f:
                tensors.append(f.get_tensor(k))
        _assign(chunk, name, target, is_buffer, tensors)

    if unmapped:
        logger.warning("HY4-Flash HF loader: %d unmapped Megatron params (first 5: %s)", len(unmapped), unmapped[:5])
    if missing_hf:
        raise KeyError(f"HY4-Flash HF loader missing {len(missing_hf)} checkpoint keys: {missing_hf[:10]}")
    logger.info(
        "HY4-Flash HF loader: successfully loaded %d tensors (ep_rank=%d/%d) from %s",
        loaded_count,
        ep_rank,
        ep_size,
        load_path,
    )
