"""Megatron/Miles model plugin for Tencent Hunyuan-4-Flash (`hy_v4_flash`).

Matches the exact architecture and parameter naming of `HYV4FlashForConditionalGeneration`
(text backbone `HYV4FlashForCausalLM`):
  - 42 layers: layer 0 dense MLP + layers 1..41 LatentMoE (512 routed + 1 shared, top-16)
  - Identity Hyper-Connections (iHC, hc_mult=4) on every attention and MLP block + hc_head
  - Hybrid 3:1 SWA (64 heads, window=512) / DSA (32 heads, CompressedIndexer) Gated MLA
    with learnable attention sinks and sandwich RMSNorm (`post_proj_norm`, `combine_output_norm`,
    `post_fc2_norm`)
  - 4-layer Engram conditional memory at 0-indexed layers [1, 11, 21, 31] (1-indexed [2, 12, 22, 32]),
    with the 63.5B n-gram table frozen by default for RL.
"""

from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TELinear,
    TENorm,
    TERowParallelLinear,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import set_tensor_model_parallel_attributes
from megatron.core.transformer.attention_output_gate import apply_attention_output_gate
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import (
    HyperConnectionTransformerLayer,
    TransformerLayer,
    TransformerLayerSubmodules,
)

# 0-indexed DSA layers in the 42-layer HY4-Flash hybrid 1:3 layout:
# 2x DSA -> 10x (3x SWA -> DSA)
DEFAULT_HY4_FLASH_DSA_LAYERS = frozenset({0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41})
# 0-indexed Engram layers (config.engram_layer_ids = [2, 12, 22, 32] is 1-indexed)
DEFAULT_HY4_FLASH_ENGRAM_LAYERS = frozenset({1, 11, 21, 31})


def _rms_norm_fp32(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


class HYV4FlashIHCPre(nn.Module):
    """Identity Hyper-Connections pre/post gate generator (FP32 parameters)."""

    def __init__(self, hidden_size: int, hc_mult: int = 4, hc_magnitude: float = 2.0, hc_eps: float = 1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.hc_magnitude = hc_magnitude
        self.hc_eps = hc_eps

        self.hc_fn = nn.Parameter(torch.empty(2 * hc_mult, hidden_size * hc_mult, dtype=torch.float32))
        self.hc_base = nn.Parameter(torch.empty(2 * hc_mult, dtype=torch.float32))
        self.hc_scale = nn.Parameter(torch.empty(2, dtype=torch.float32))
        for p in (self.hc_fn, self.hc_base, self.hc_scale):
            mark_keep_in_fp32(p)

    def forward(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map multi-stream residual [..., hc_mult, H] -> (block_input [..., H], post_gates [..., hc_mult])."""
        orig_shape = residual.shape[:-2]
        flat = residual.reshape(-1, self.hc_mult * self.hidden_size)
        normed = _rms_norm_fp32(flat, self.hc_eps)
        logits = F.linear(normed, self.hc_fn)
        pre_raw, post_raw = logits.chunk(2, dim=-1)
        pre_base, post_base = self.hc_base.chunk(2, dim=-1)
        pre = torch.sigmoid(pre_raw * self.hc_scale[0] + pre_base)
        post = self.hc_magnitude * torch.sigmoid(post_raw * self.hc_scale[1] + post_base)

        res_f = residual.reshape(-1, self.hc_mult, self.hidden_size).float()
        x = torch.einsum("bm,bmh->bh", pre, res_f).to(residual.dtype)
        return x.reshape(*orig_shape, self.hidden_size), post.reshape(*orig_shape, self.hc_mult)

    @staticmethod
    def apply_post(residual: torch.Tensor, block_out: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        """Scatter block_out [..., H] back into multi-stream residual [..., hc_mult, H]."""
        return (residual.float() + post.unsqueeze(-1) * block_out.float().unsqueeze(-2)).to(residual.dtype)


class HYV4FlashIHCHead(nn.Module):
    """Final multi-stream contraction before final RMSNorm and lm_head."""

    def __init__(self, hidden_size: int, hc_mult: int = 4, hc_eps: float = 1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.hc_eps = hc_eps

        self.hc_head_fn = nn.Parameter(torch.empty(hc_mult, hidden_size * hc_mult, dtype=torch.float32))
        self.hc_head_base = nn.Parameter(torch.empty(hc_mult, dtype=torch.float32))
        self.hc_head_scale = nn.Parameter(torch.empty(1, dtype=torch.float32))
        for p in (self.hc_head_fn, self.hc_head_base, self.hc_head_scale):
            mark_keep_in_fp32(p)

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        orig_shape = residual.shape[:-2]
        flat = residual.reshape(-1, self.hc_mult * self.hidden_size)
        normed = _rms_norm_fp32(flat, self.hc_eps)
        w = torch.sigmoid(F.linear(normed, self.hc_head_fn) * self.hc_head_scale + self.hc_head_base)
        res_f = residual.reshape(-1, self.hc_mult, self.hidden_size).float()
        out = torch.einsum("bm,bmh->bh", w, res_f).to(residual.dtype)
        return out.reshape(*orig_shape, self.hidden_size)


class HYV4FlashCompressedIndexer(nn.Module):
    """Coarse-only IndexPool indexer used on HY4-Flash DSA layers."""

    def __init__(
        self,
        hidden_size: int,
        q_lora_rank: int = 1024,
        index_n_heads: int = 16,
        index_head_dim: int = 128,
        compress_ratio: int = 4,
        eps: float = 1e-5,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.compress_ratio = compress_ratio

        self.query_projection = nn.Linear(q_lora_rank, index_n_heads * index_head_dim, bias=False, dtype=dtype)
        self.token_key_projection = nn.Linear(hidden_size, index_head_dim, bias=False, dtype=dtype)
        self.token_key_norm = nn.LayerNorm(index_head_dim, eps=eps, bias=False, dtype=dtype)
        self.head_weight_projection = nn.Linear(hidden_size, index_n_heads, bias=False, dtype=dtype)

        # FP32 pooling projections matching checkpoint dtypes
        self.intra_group_ape = nn.Parameter(torch.empty(compress_ratio, index_head_dim, dtype=torch.float32))
        self.key_value_projection = nn.Linear(index_head_dim, index_head_dim, bias=False, dtype=torch.float32)
        self.key_gate_projection = nn.Linear(index_head_dim, index_head_dim, bias=False, dtype=torch.float32)
        self.key_norm = nn.LayerNorm(index_head_dim, eps=eps, bias=False, dtype=torch.float32)
        for p in (
            self.intra_group_ape,
            self.key_value_projection.weight,
            self.key_gate_projection.weight,
            self.key_norm.weight,
        ):
            mark_keep_in_fp32(p)


class HYV4FlashEngram(nn.Module):
    """4-layer Engram conditional memory module for HY4-Flash.

    By default (`freeze_table=True`), the massive 63.5B n-gram embedding table
    (`multi_head_embedding.embedding.weight`) is kept frozen (`requires_grad=False`)
    so RL does not allocate AdamW optimizer states or sync 63.5B parameters per step.
    """

    def __init__(
        self,
        hidden_size: int = 3072,
        hc_mult: int = 4,
        n_heads: int = 16,
        head_dim: int = 96,
        total_vocab_rows: int = 0,
        eps: float = 1e-5,
        freeze_table: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.total_width = n_heads * head_dim
        self.eps = eps
        self.freeze_table = freeze_table

        # Lazily materialized when loaded from checkpoint to avoid unnecessary init allocs.
        self.multi_head_embedding = nn.Module()
        self.multi_head_embedding.embedding = nn.Module()
        self.multi_head_embedding.embedding.weight = nn.Parameter(
            torch.empty(total_vocab_rows, head_dim, dtype=dtype),
            requires_grad=not freeze_table,
        )
        self.register_buffer("lookup_table", torch.empty(0, dtype=torch.int64), persistent=True)

        self.lookup_per_head_norms = nn.ParameterList(
            [nn.Parameter(torch.ones(head_dim, dtype=dtype)) for _ in range(n_heads)]
        )
        self.key_projs = nn.ModuleList(
            [nn.Linear(self.total_width, hidden_size, bias=True, dtype=dtype) for _ in range(hc_mult)]
        )
        self.value_proj = nn.Linear(self.total_width, hidden_size, bias=True, dtype=dtype)
        self.norm_key = nn.ParameterList(
            [nn.Parameter(torch.ones(hidden_size, dtype=dtype)) for _ in range(hc_mult)]
        )
        self.norm_query = nn.ParameterList(
            [nn.Parameter(torch.ones(hidden_size, dtype=dtype)) for _ in range(hc_mult)]
        )
        self.unified_per_hc_scales = nn.ParameterList(
            [nn.Parameter(torch.zeros(hidden_size, dtype=dtype)) for _ in range(hc_mult)]
        )
        self.unified_pre_gamma = nn.Parameter(torch.ones(hidden_size, dtype=dtype))

        if freeze_table:
            for p in self.parameters():
                p.requires_grad_(False)

    def forward(self, residual: torch.Tensor, hashes: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Apply Engram gated addition to residual [T, hc_mult, H] when hashes [T, n_heads] are provided."""
        table = getattr(self, "_cpu_embedding_table", None)
        if table is None or table.numel() == 0:
            table = self.multi_head_embedding.embedding.weight
        if hashes is None or table.numel() == 0:
            return residual

        # Gather n-gram rows and apply per-head RMSNorm
        valid = hashes >= 0
        safe_idx = hashes.clamp(min=0, max=table.shape[0] - 1).to(torch.long)
        if table.device.type == "cpu":
            gathered = table[safe_idx.cpu()].to(device=residual.device, dtype=torch.float32, non_blocking=True)
        else:
            gathered = table[safe_idx].float()  # [T, n_heads, head_dim]
        gathered = gathered * valid.unsqueeze(-1).float()
        normed_heads = []
        for h in range(self.n_heads):
            g = _rms_norm_fp32(gathered[:, h, :], self.eps) * self.lookup_per_head_norms[h].float()
            normed_heads.append(g)
        x = torch.cat(normed_heads, dim=-1).to(self.value_proj.weight.dtype)  # [T, total_width]

        v = self.value_proj(x).float()
        v = _rms_norm_fp32(v, self.eps) * self.unified_pre_gamma.float()
        inv_sqrt_d = 1.0 / math.sqrt(self.hidden_size)

        res_f = residual.float()
        streams = []
        for m in range(self.hc_mult):
            k = self.key_projs[m](x).float()
            k_n = _rms_norm_fp32(k, self.eps) * self.norm_key[m].float()
            q_n = _rms_norm_fp32(res_f[:, m, :], self.eps) * self.norm_query[m].float()
            gate = torch.sigmoid((q_n * k_n).sum(dim=-1, keepdim=True) * inv_sqrt_d)
            streams.append(res_f[:, m, :] + gate * (v * self.unified_per_hc_scales[m].float()))
        return torch.stack(streams, dim=1).to(residual.dtype)


class HYV4FlashAttention(MegatronModule):
    """Hybrid SWA (64-head) / DSA (32-head) Gated MLA with learnable sinks and sandwich norm."""

    def __init__(
        self,
        config: TransformerConfig,
        submodules=None,
        layer_number: int = 1,
        attn_mask_type=None,
        attention_type: str = None,
        cp_comm_type: str = None,
        pg_collection=None,
        **kwargs,
    ):
        super().__init__(config=config)
        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp"])
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp
        self.layer_id = layer_number - 1
        self.is_dsa_layer = self.layer_id in DEFAULT_HY4_FLASH_DSA_LAYERS

        self.hidden_size = config.hidden_size
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_head_dim
        self.qk_rope_head_dim = config.qk_pos_emb_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.eps = config.layernorm_epsilon

        swa_heads = getattr(config, "hy4_flash_swa_num_attention_heads", 64)
        self.num_attention_heads = config.num_attention_heads if self.is_dsa_layer else swa_heads
        self.num_local_heads = self.num_attention_heads // config.tensor_model_parallel_size
        self.sliding_window = None if self.is_dsa_layer else getattr(config, "hy4_flash_sliding_window", 512)

        config_no_sp = copy.copy(config)
        config_no_sp.sequence_parallel = False

        self.linear_q_down_proj = TELinear(
            self.hidden_size,
            self.q_lora_rank,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        self.q_layernorm = TENorm(config_no_sp, self.q_lora_rank, eps=self.eps)
        self.linear_q_up_proj = TEColumnParallelLinear(
            self.q_lora_rank,
            self.num_attention_heads * self.qk_head_dim,
            config=config_no_sp,
            init_method=config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )
        self.linear_kv_down_proj = TELinear(
            self.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        self.kv_layernorm = TENorm(config_no_sp, self.kv_lora_rank, eps=self.eps)
        self.linear_kv_up_proj = TEColumnParallelLinear(
            self.kv_lora_rank,
            self.num_attention_heads * (self.qk_nope_head_dim + self.v_head_dim),
            config=config_no_sp,
            init_method=config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )
        self.linear_gate = TEColumnParallelLinear(
            self.hidden_size,
            self.num_attention_heads * self.v_head_dim,
            config=config_no_sp,
            init_method=config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )
        self.linear_proj = TERowParallelLinear(
            self.num_attention_heads * self.v_head_dim,
            self.hidden_size,
            config=config_no_sp,
            init_method=config.init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )
        self.post_proj_norm = TENorm(config_no_sp, self.hidden_size, eps=self.eps)

        self.learnable_sink_param = nn.Parameter(torch.zeros(self.num_local_heads, dtype=torch.float32))
        mark_keep_in_fp32(self.learnable_sink_param)
        set_tensor_model_parallel_attributes(self.learnable_sink_param, is_parallel=True, dim=0, stride=1)

        self.compressed_indexer = (
            HYV4FlashCompressedIndexer(
                hidden_size=self.hidden_size,
                q_lora_rank=self.q_lora_rank,
                index_n_heads=getattr(config, "hy4_flash_index_n_heads", 16),
                index_head_dim=getattr(config, "hy4_flash_index_head_dim", 128),
                compress_ratio=getattr(config, "hy4_flash_compress_ratio", 4),
                eps=self.eps,
                dtype=config.params_dtype,
            )
            if self.is_dsa_layer
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        key_value_states=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        sequence_len_offset=None,
    ):
        # Eager reference MLA path with output gating + sandwich norm;
        # production long-context training replaces core SDPA with sparse/SWA FlashMLA.
        q_lat, _ = self.linear_q_down_proj(hidden_states)
        q_lat = self.q_layernorm(q_lat)
        q, _ = self.linear_q_up_proj(q_lat)

        kv_lat_and_pe, _ = self.linear_kv_down_proj(hidden_states)
        kv_lat, k_pe = torch.split(kv_lat_and_pe, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_lat = self.kv_layernorm(kv_lat)
        kv, _ = self.linear_kv_up_proj(kv_lat)

        s, b = hidden_states.shape[0], hidden_states.shape[1]
        q = q.view(s, b, self.num_local_heads, self.qk_head_dim)
        kv = kv.view(s, b, self.num_local_heads, self.qk_nope_head_dim + self.v_head_dim)
        k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_pe = k_pe.view(s, b, 1, self.qk_rope_head_dim).expand(-1, -1, self.num_local_heads, -1)
        k = torch.cat([k_nope, k_pe], dim=-1)

        # [b, h, s, d]
        q_bh = q.permute(1, 2, 0, 3)
        k_bh = k.permute(1, 2, 0, 3)
        v_bh = v.permute(1, 2, 0, 3)

        # Apply RoPE to the rope slice (last qk_rope_head_dim dims)
        rope_dim = self.qk_rope_head_dim
        theta = 10000000.0 if self.is_dsa_layer else 10000.0
        pos = torch.arange(s, device=q_bh.device, dtype=torch.float32)
        inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=q_bh.device, dtype=torch.float32) / rope_dim))
        freqs = torch.outer(pos, inv_freq)
        cos = freqs.cos().to(q_bh.dtype)[None, None, :, :]
        sin = freqs.sin().to(q_bh.dtype)[None, None, :, :]

        def _apply_rope(x_rope: torch.Tensor) -> torch.Tensor:
            x1, x2 = x_rope[..., ::2], x_rope[..., 1::2]
            return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

        q_bh = torch.cat([q_bh[..., :-rope_dim], _apply_rope(q_bh[..., -rope_dim:])], dim=-1)
        k_bh = torch.cat([k_bh[..., :-rope_dim], _apply_rope(k_bh[..., -rope_dim:])], dim=-1)

        # Sliding-window causal mask (window=512) for SWA layers; causal SDPA for DSA layers
        if self.sliding_window is not None and s > self.sliding_window:
            idx_q = torch.arange(s, device=q_bh.device)[:, None]
            idx_k = torch.arange(s, device=q_bh.device)[None, :]
            swa_mask = (idx_k <= idx_q) & ((idx_q - idx_k) < self.sliding_window)
            attn_out = F.scaled_dot_product_attention(q_bh, k_bh, v_bh, attn_mask=swa_mask)
        else:
            attn_out = F.scaled_dot_product_attention(q_bh, k_bh, v_bh, is_causal=True)
        attn_out = attn_out.permute(2, 0, 1, 3).contiguous().view(s, b, self.num_local_heads * self.v_head_dim)

        gate, _ = self.linear_gate(hidden_states)
        attn_out = apply_attention_output_gate(attn_out, gate, "elementwise", cast_mode="before")
        out, bias = self.linear_proj(attn_out)
        out = self.post_proj_norm(out)
        return out, bias


class HYV4FlashDenseMLP(MegatronModule):
    """Layer-0 dense SwiGLU MLP with sandwich `post_fc2_norm`."""

    def __init__(self, config: TransformerConfig, pg_collection=None, **kwargs):
        super().__init__(config=config)
        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp"])
        self.tp_group = pg_collection.tp
        config_no_sp = copy.copy(config)
        config_no_sp.sequence_parallel = False

        self.linear_fc1 = TEColumnParallelLinear(
            config.hidden_size,
            2 * config.ffn_hidden_size,
            config=config_no_sp,
            init_method=config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )
        self.linear_fc2 = TERowParallelLinear(
            config.ffn_hidden_size,
            config.hidden_size,
            config=config_no_sp,
            init_method=config.init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )
        self.post_fc2_norm = TENorm(config_no_sp, config.hidden_size, eps=config.layernorm_epsilon)
        self.swiglu_limit = getattr(config, "activation_func_clamp_value", 10.0)

    def forward(self, hidden_states: torch.Tensor):
        fc1_out, _ = self.linear_fc1(hidden_states)
        gate, up = fc1_out.chunk(2, dim=-1)
        if self.swiglu_limit is not None:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        out, bias = self.linear_fc2(F.silu(gate) * up)
        return self.post_fc2_norm(out), bias


class HYV4FlashLatentMoE(MegatronModule):
    """HY4-Flash LatentMoE: router & shared expert on H=3072, 512 routed experts on latent=1536."""

    def __init__(self, config: TransformerConfig, layer_number: int = 2, pg_collection=None, **kwargs):
        super().__init__(config=config)
        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "ep"])
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp
        self.ep_group = getattr(pg_collection, "ep", None)
        self.ep_size = self.ep_group.size() if self.ep_group is not None else 1
        self.ep_rank = self.ep_group.rank() if self.ep_group is not None else 0

        self.hidden_size = config.hidden_size
        self.latent_size = getattr(config, "hy4_flash_routed_expert_hidden_size", 1536)
        self.moe_intermediate_size = config.moe_ffn_hidden_size
        self.num_experts = config.num_moe_experts
        self.num_local_experts = self.num_experts // self.ep_size
        self.top_k = config.moe_router_topk
        self.routed_scaling_factor = getattr(config, "moe_router_topk_scaling_factor", 3.998)
        self.swiglu_limit = getattr(config, "activation_func_clamp_value", 10.0)

        config_no_sp = copy.copy(config)
        config_no_sp.sequence_parallel = False

        # Router on full hidden_size
        self.router = nn.Module()
        self.router.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, dtype=config.params_dtype))
        self.router.expert_bias = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))
        mark_keep_in_fp32(self.router.expert_bias)

        # Latent projections for routed experts
        self.routed_expert_down_proj = nn.Linear(self.hidden_size, self.latent_size, bias=False, dtype=config.params_dtype)
        self.routed_expert_up_proj = nn.Linear(self.latent_size, self.hidden_size, bias=False, dtype=config.params_dtype)

        # Local EP slice of packed 3D routed experts matching checkpoint layout
        self.experts = nn.Module()
        self.experts.gate_up_proj = nn.Parameter(
            torch.empty(self.num_local_experts, 2 * self.moe_intermediate_size, self.latent_size, dtype=config.params_dtype)
        )
        self.experts.down_proj = nn.Parameter(
            torch.empty(self.num_local_experts, self.latent_size, self.moe_intermediate_size, dtype=config.params_dtype)
        )

        # Shared expert on full hidden_size
        self.shared_experts = nn.Module()
        self.shared_experts.linear_fc1 = TEColumnParallelLinear(
            self.hidden_size,
            2 * self.moe_intermediate_size,
            config=config_no_sp,
            init_method=config.init_method,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )
        self.shared_experts.linear_fc2 = TERowParallelLinear(
            self.moe_intermediate_size,
            self.hidden_size,
            config=config_no_sp,
            init_method=config.init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )
        self.combine_output_norm = TENorm(config_no_sp, self.hidden_size, eps=config.layernorm_epsilon)

    def forward(self, hidden_states: torch.Tensor):
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden_size)

        # Sigmoid routing with expert_bias & renormalization
        logits = F.linear(x.float(), self.router.weight.float())
        scores = torch.sigmoid(logits)
        biased = scores + self.router.expert_bias.float()
        _, topk_idx = torch.topk(biased, k=self.top_k, dim=-1)
        topk_w = scores.gather(-1, topk_idx)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scaling_factor

        latent = self.routed_expert_down_proj(x)
        routed_latent = torch.zeros_like(latent, dtype=torch.float32)
        local_start = self.ep_rank * self.num_local_experts
        local_end = local_start + self.num_local_experts

        for local_e in range(self.num_local_experts):
            global_e = local_start + local_e
            mask = topk_idx == global_e
            if not mask.any():
                continue
            tok_idx, k_pos = mask.nonzero(as_tuple=True)
            inp = latent[tok_idx]
            gu = F.linear(inp, self.experts.gate_up_proj[local_e])
            g, u = gu.chunk(2, dim=-1)
            if self.swiglu_limit is not None:
                g = g.clamp(max=self.swiglu_limit)
                u = u.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            h = F.linear(F.silu(g) * u, self.experts.down_proj[local_e]).float()
            routed_latent.index_add_(0, tok_idx, h * topk_w[tok_idx, k_pos].unsqueeze(-1))

        if self.ep_size > 1:
            torch.distributed.all_reduce(routed_latent, group=self.ep_group)

        routed = self.routed_expert_up_proj(routed_latent.to(hidden_states.dtype))

        sh_fc1, _ = self.shared_experts.linear_fc1(hidden_states)
        sg, su = sh_fc1.chunk(2, dim=-1)
        shared, _ = self.shared_experts.linear_fc2(F.silu(sg) * su)

        out = self.combine_output_norm(routed.reshape(orig_shape) + shared)
        return out, None


class HYV4FlashTransformerLayer(TransformerLayer):
    """Single HY4-Flash decoder layer combining iHC, optional Engram, Hybrid MLA, and LatentMoE."""

    def __init__(
        self,
        config: TransformerConfig,
        submodules: TransformerLayerSubmodules,
        layer_number: int = 1,
        hidden_dropout: Optional[float] = None,
        pg_collection=None,
        vp_stage: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            hidden_dropout=hidden_dropout,
            pg_collection=pg_collection,
            vp_stage=vp_stage,
            **kwargs,
        )
        layer_id = layer_number - 1
        hc_mult = getattr(config, "hy4_flash_hc_mult", 4)
        hc_mag = getattr(config, "hy4_flash_hc_magnitude", 2.0)
        hc_eps = getattr(config, "hy4_flash_hc_eps", 1e-6)

        self.hc_attn_pre = HYV4FlashIHCPre(config.hidden_size, hc_mult, hc_mag, hc_eps)
        self.hc_mlp_pre = HYV4FlashIHCPre(config.hidden_size, hc_mult, hc_mag, hc_eps)
        self.engram_layer = (
            HYV4FlashEngram(
                hidden_size=config.hidden_size,
                hc_mult=hc_mult,
                eps=config.layernorm_epsilon,
                freeze_table=getattr(config, "hy4_flash_freeze_engram", True),
                dtype=config.params_dtype,
            )
            if layer_id in DEFAULT_HY4_FLASH_ENGRAM_LAYERS
            else None
        )


def get_hy_v4_flash_spec(args, config: TransformerConfig, vp_stage: Optional[int] = None):
    """Return the Megatron TransformerBlockSubmodules spec for HY4-Flash with native 4-stream iHC."""
    from megatron.core.transformer.transformer_block import (
        TransformerBlockSubmodules,
        get_num_layers_to_build,
    )
    from megatron.core.transformer.transformer_layer import get_transformer_layer_offset
    from miles_plugins.models.hy_v4_flash.hyper_connection import (
        HYV4FlashEngramHyperConnection,
        HYV4FlashHCHeadContraction,
        HYV4FlashHyperConnection,
    )

    config.enable_hyper_connections = True
    config.num_residual_streams = getattr(config, "hy4_flash_hc_mult", 4)

    num_layers_to_build = get_num_layers_to_build(config, vp_stage=vp_stage)
    offset = get_transformer_layer_offset(config, vp_stage=vp_stage)

    layer_specs = []
    for local_idx in range(num_layers_to_build):
        global_idx = local_idx + offset
        mlp_module = HYV4FlashDenseMLP if global_idx == 0 else HYV4FlashLatentMoE
        attn_hc_module = (
            HYV4FlashEngramHyperConnection
            if global_idx in DEFAULT_HY4_FLASH_ENGRAM_LAYERS
            else HYV4FlashHyperConnection
        )
        layer_specs.append(
            ModuleSpec(
                module=HyperConnectionTransformerLayer,
                submodules=TransformerLayerSubmodules(
                    input_layernorm=TENorm,
                    self_attention=ModuleSpec(module=HYV4FlashAttention),
                    self_attention_hyper_connection=ModuleSpec(module=attn_hc_module),
                    pre_mlp_layernorm=TENorm,
                    mlp=ModuleSpec(module=mlp_module),
                    mlp_hyper_connection=ModuleSpec(module=HYV4FlashHyperConnection),
                ),
            )
        )
    return TransformerBlockSubmodules(
        layer_specs=layer_specs,
        layer_norm=TENorm,
        hc_head_contraction=ModuleSpec(module=HYV4FlashHCHeadContraction),
    )
