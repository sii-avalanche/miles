"""HY4-Flash Identity Hyper-Connections (iHC) and Engram hook for Megatron's HC ModuleSpec slots."""

from __future__ import annotations

import contextvars
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from megatron.core.tensor_parallel.random import is_checkpointing
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.transformer_config import TransformerConfig

# Per-microbatch side channel: maps 0-indexed layer_id -> [S, B, n_heads] int64 hashes
_ENGRAM_BATCH: contextvars.ContextVar[Optional[dict[int, Tensor]]] = contextvars.ContextVar(
    "hy4_flash_engram_batch", default=None
)


def publish_engram_batch(layer_hashes: Optional[dict[int, Tensor]]) -> None:
    _ENGRAM_BATCH.set(layer_hashes)


def clear_engram_batch() -> None:
    _ENGRAM_BATCH.set(None)


def current_engram_batch() -> Optional[dict[int, Tensor]]:
    return _ENGRAM_BATCH.get()


def _rms_norm_fp32(x: Tensor, eps: float) -> Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


class HYV4FlashHyperConnection(MegatronModule):
    """Per-layer iHC filling Megatron's self_attention_hyper_connection / mlp_hyper_connection slots.

    Input hidden_states has widened shape `[S, B, hc_mult * H]` (Megatron native HC layout).
    """

    def __init__(self, config: TransformerConfig, layer_number: int = 1, **kwargs):
        super().__init__(config)
        self.layer_number = layer_number
        self.layer_id = layer_number - 1
        self.hidden_size = config.hidden_size
        self.hc_mult = getattr(config, "hy4_flash_hc_mult", getattr(config, "num_residual_streams", 4))
        self.hc_magnitude = getattr(config, "hy4_flash_hc_magnitude", 2.0)
        self.hc_eps = getattr(config, "hy4_flash_hc_eps", 1e-6)

        self.hc_fn = torch.nn.Parameter(
            torch.empty(2 * self.hc_mult, self.hidden_size * self.hc_mult, dtype=torch.float32)
        )
        self.hc_base = torch.nn.Parameter(torch.empty(2 * self.hc_mult, dtype=torch.float32))
        self.hc_scale = torch.nn.Parameter(torch.empty(2, dtype=torch.float32))
        for p in (self.hc_fn, self.hc_base, self.hc_scale):
            mark_keep_in_fp32(p)
            p.sequence_parallel = config.sequence_parallel

    def forward(
        self,
        hidden_states: Tensor,
        mhc_recompute_manager=None,
        output_slot=None,
    ) -> tuple[Tensor, None, Tensor, Tensor]:
        """Returns (aggregated [S, B, H], h_res=None, h_post [S, B, hc_mult], original_residual [S, B, hc_mult*H])."""
        orig_prefix = hidden_states.shape[:-1]
        flat = hidden_states.reshape(-1, self.hc_mult * self.hidden_size)
        normed = _rms_norm_fp32(flat, self.hc_eps)
        logits = F.linear(normed, self.hc_fn)
        pre_raw, post_raw = logits.chunk(2, dim=-1)
        pre_base, post_base = self.hc_base.chunk(2, dim=-1)
        pre = torch.sigmoid(pre_raw * self.hc_scale[0] + pre_base)
        post = self.hc_magnitude * torch.sigmoid(post_raw * self.hc_scale[1] + post_base)

        streams = flat.reshape(-1, self.hc_mult, self.hidden_size).float()
        aggregated = torch.einsum("bm,bmh->bh", pre, streams).to(hidden_states.dtype)
        return (
            aggregated.reshape(*orig_prefix, self.hidden_size),
            None,
            post.reshape(*orig_prefix, self.hc_mult),
            hidden_states,
        )

    def fused_h_res_h_post_bda(
        self,
        h_res: Tensor | None,
        original_residual: Tensor,
        h_post: Tensor,
        layer_output_with_bias,
        dropout_prob: float,
        training: bool,
        fused: bool,
        manager=None,
    ) -> Tensor:
        if isinstance(layer_output_with_bias, tuple):
            x, bias = layer_output_with_bias
        else:
            x, bias = layer_output_with_bias, None

        if bias is not None:
            x = x + bias.view(*([1] * (x.dim() - 1)), -1)
        if dropout_prob > 0.0 and training:
            x = F.dropout(x, p=dropout_prob)

        orig_shape = original_residual.shape
        streams = original_residual.reshape(-1, self.hc_mult, self.hidden_size).float()
        post = h_post.reshape(-1, self.hc_mult, 1)
        x_f = x.reshape(-1, 1, self.hidden_size).float()
        return (streams + post * x_f).to(original_residual.dtype).reshape(orig_shape)


class HYV4FlashEngramHyperConnection(HYV4FlashHyperConnection):
    """Attention-site iHC on Engram layers [1, 11, 21, 31]: applies frozen Engram before iHC read."""

    def __init__(self, config: TransformerConfig, layer_number: int = 2, **kwargs):
        super().__init__(config, layer_number=layer_number)
        from miles_plugins.models.hy_v4_flash.hy_v4_flash import HYV4FlashEngram

        self.engram_layer = HYV4FlashEngram(
            hidden_size=config.hidden_size,
            hc_mult=self.hc_mult,
            eps=config.layernorm_epsilon,
            freeze_table=getattr(config, "hy4_flash_freeze_engram", True),
            dtype=config.params_dtype,
        )
        self._engram_recompute_fifo: list[Optional[Tensor]] = []

    def _resolve_layer_hashes(self) -> Optional[Tensor]:
        if is_checkpointing() and torch.is_grad_enabled():
            if self._engram_recompute_fifo:
                return self._engram_recompute_fifo.pop(0)
            return None
        batch = current_engram_batch()
        hashes = batch.get(self.layer_id) if batch is not None else None
        if is_checkpointing():
            self._engram_recompute_fifo.append(hashes)
        return hashes

    def forward(
        self,
        hidden_states: Tensor,
        mhc_recompute_manager=None,
        output_slot=None,
    ) -> tuple[Tensor, None, Tensor, Tensor]:
        hashes = self._resolve_layer_hashes()
        if hashes is not None and self.engram_layer.multi_head_embedding.embedding.weight.numel() > 0:
            orig_shape = hidden_states.shape
            streams = hidden_states.reshape(-1, self.hc_mult, self.hidden_size)
            flat_hashes = hashes.reshape(-1, hashes.shape[-1])
            streams = self.engram_layer(streams, flat_hashes)
            hidden_states = streams.reshape(orig_shape)
        return super().forward(
            hidden_states,
            mhc_recompute_manager=mhc_recompute_manager,
            output_slot=output_slot,
        )


class HYV4FlashHCHeadContraction(MegatronModule):
    """Model-level iHC output contraction `[S, B, hc_mult * H] -> [S, B, H]` before final RMSNorm."""

    def __init__(self, config: TransformerConfig, **kwargs):
        super().__init__(config)
        self.hidden_size = config.hidden_size
        self.hc_mult = getattr(config, "hy4_flash_hc_mult", getattr(config, "num_residual_streams", 4))
        self.hc_eps = getattr(config, "hy4_flash_hc_eps", 1e-6)

        self.hc_head_fn = torch.nn.Parameter(
            torch.empty(self.hc_mult, self.hidden_size * self.hc_mult, dtype=torch.float32)
        )
        self.hc_head_base = torch.nn.Parameter(torch.empty(self.hc_mult, dtype=torch.float32))
        self.hc_head_scale = torch.nn.Parameter(torch.empty(1, dtype=torch.float32))
        for p in (self.hc_head_fn, self.hc_head_base, self.hc_head_scale):
            mark_keep_in_fp32(p)
            p.sequence_parallel = config.sequence_parallel

    def forward(self, hidden_states: Tensor) -> Tensor:
        orig_prefix = hidden_states.shape[:-1]
        flat = hidden_states.reshape(-1, self.hc_mult * self.hidden_size)
        normed = _rms_norm_fp32(flat, self.hc_eps)
        w = torch.sigmoid(F.linear(normed, self.hc_head_fn) * self.hc_head_scale + self.hc_head_base)
        streams = flat.reshape(-1, self.hc_mult, self.hidden_size).float()
        out = torch.einsum("bm,bmh->bh", w, streams).to(hidden_states.dtype)
        return out.reshape(*orig_prefix, self.hidden_size)
