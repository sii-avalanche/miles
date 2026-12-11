"""Identity Hyper-Connection (iHC / mHC-ID) module for N266 / DeepSeek-V4-Flash."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from megatron.core.transformer.hyper_connection import (
    BroadcastTensorFused,
    HyperConnectionModule,
    native_fused_add_3,
)
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig


@torch.compile
def _compiled_ihc_compute_mappings(
    x: Tensor,
    weight: Tensor,
    alpha_pre: Tensor,
    alpha_post: Tensor,
    bias: Tensor,
    n: int,
    hidden_size: int,
    norm_eps: float,
    compute_h_eps: float,
) -> Tuple[Tensor, Tensor]:
    s, b, _ = x.shape
    x_flat = x.reshape(s * b, n * hidden_size).float()
    rsqrt = torch.rsqrt(x_flat.square().mean(dim=-1, keepdim=True) + norm_eps)
    mixes = F.linear(x_flat, weight.float()) * rsqrt
    h_pre = torch.sigmoid(mixes[..., :n] * alpha_pre.float() + bias[:n].float()) + compute_h_eps
    h_post = 2.0 * torch.sigmoid(mixes[..., n:] * alpha_post.float() + bias[n:].float())
    return h_pre.view(s, b, n), h_post.view(s, b, n)


@torch.compile
def _compiled_ihc_aggregate(x: Tensor, h_pre: Tensor, n: int, hidden_size: int) -> Tensor:
    s, b, _ = x.shape
    x_streams = x.view(s, b, n, hidden_size).float()
    return torch.sum(h_pre.float().unsqueeze(-1) * x_streams, dim=2).to(x.dtype)


class _IHCAggregateInto(torch.autograd.Function):
    """FP32 n-stream iHC aggregation that writes directly into caller-owned detached storage."""

    @staticmethod
    def forward(ctx, x: Tensor, h_pre: Tensor, out: Tensor) -> Tensor:
        if h_pre.dim() != 3 or x.dim() != 3:
            raise ValueError(
                f"iHC-aggregate expects 3D x [s, b, n*C] and h_pre [s, b, n], got {tuple(x.shape)} and {tuple(h_pre.shape)}"
            )
        s, b, n = h_pre.shape
        if x.shape[:2] != (s, b) or n <= 0 or x.shape[2] % n != 0:
            raise ValueError(
                f"iHC-aggregate input shape {tuple(x.shape)} incompatible with h_pre shape {tuple(h_pre.shape)}"
            )
        hidden_size = x.shape[2] // n
        expected_shape = (s, b, hidden_size)
        if out.shape != expected_shape:
            raise ValueError(
                f"iHC-aggregate output shape {tuple(out.shape)} does not match {expected_shape}"
            )
        if out.dtype != x.dtype or out.device != x.device:
            raise ValueError("iHC-aggregate output dtype/device must match x")
        if not out.is_contiguous():
            raise ValueError("iHC-aggregate caller-owned output must be contiguous")
        if out.requires_grad:
            raise ValueError("iHC-aggregate caller-owned output must be a detached tensor")

        if x.is_cuda and os.environ.get("MILES_DISABLE_IHC_COMPILE", "0") != "1":
            res = _compiled_ihc_aggregate(x, h_pre, n, hidden_size)
        else:
            x_streams = x.view(s, b, n, hidden_size).float()
            res = torch.sum(h_pre.float().unsqueeze(-1) * x_streams, dim=2).to(x.dtype)

        with torch.no_grad():
            out.copy_(res)
        ctx.save_for_backward(x, h_pre)
        # Return a fresh TensorImpl view aliasing `out` so autograd attaches grad_fn to the
        # returned view while keeping the caller's input arena tensor `out.requires_grad == False`.
        return out.view_as(out)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        x, h_pre = ctx.saved_tensors
        s, b, n = h_pre.shape
        hidden_size = x.shape[2] // n
        grad_output_fp32 = grad_output.float().unsqueeze(2)
        x_streams_fp32 = x.view(s, b, n, hidden_size).float()
        grad_x = (grad_output_fp32 * h_pre.float().unsqueeze(-1)).reshape(s, b, n * hidden_size)
        grad_h_pre = torch.sum(grad_output_fp32 * x_streams_fp32, dim=-1)
        return grad_x.to(dtype=x.dtype), grad_h_pre.to(dtype=h_pre.dtype), None


@torch.compile
def _compiled_ihc_apply_h_post(x: Tensor, h_post: Tensor, n: int) -> Tensor:
    s, b, _ = h_post.shape
    if x.dim() == 1:
        c = x.shape[0]
        x_expanded = x.float().view(1, 1, 1, c).expand(s, b, 1, c)
    else:
        c = x.shape[-1]
        x_expanded = x.float().unsqueeze(2)
    return (h_post.float().unsqueeze(-1) * x_expanded).to(x.dtype).view(s, b, n * c)


@torch.compile
def _compiled_ihc_post_bda(
    original_residual: Tensor,
    h_post: Tensor,
    out: Tensor,
    n: int,
    hidden_size: int,
) -> Tensor:
    s, b, _ = original_residual.shape
    expanded = h_post.float().unsqueeze(-1) * out.float().unsqueeze(2)
    res = original_residual.view(s, b, n, hidden_size).float() + expanded
    return res.to(original_residual.dtype).view(s, b, n * hidden_size)


class IdentityHyperConnectionModule(MegatronModule):
    """Identity-residual Hyper-Connection (iHC) module used by N266.

    Replaces Sinkhorn doubly-stochastic H_res mixing with a direct identity residual:
        x_in      = sum_i h_pre_i * R_i
        R'_{i}    = R_i + h_post_i * F(x_in)
    with FP32 parameters ``mapping_proj`` ([2*n, n*C]), ``bias`` ([2*n]),
    ``alpha_pre`` ([1]), and ``alpha_post`` ([1]) (no ``alpha_res``).
    """

    tensor_model_parallel = False

    def __init__(self, config: TransformerConfig, layer_number: int):
        super().__init__(config)
        self.config = config
        self.layer_number = layer_number
        self.n = config.num_residual_streams
        self.hidden_size = config.hidden_size
        self.norm_eps = config.layernorm_epsilon
        self.compute_h_eps = float(getattr(config, "hc_eps", getattr(config, "mhc_compute_h_eps", 1e-6)))

        self.mapping_proj = nn.Linear(self.n * self.hidden_size, 2 * self.n, bias=False)
        self.mapping_proj.tensor_model_parallel = False
        init_alpha = config.mhc_init_gating_factor
        self.alpha_pre = nn.Parameter(torch.full((1,), init_alpha))
        self.alpha_post = nn.Parameter(torch.full((1,), init_alpha))
        self.bias = nn.Parameter(torch.zeros(2 * self.n))

        mark_keep_in_fp32(self.mapping_proj.weight)
        mark_keep_in_fp32(self.alpha_pre)
        mark_keep_in_fp32(self.alpha_post)
        mark_keep_in_fp32(self.bias)

        self._fused_add_3_op = native_fused_add_3
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.mapping_proj.weight)
        if self.config.sequence_parallel:
            setattr(self.mapping_proj.weight, "sequence_parallel", True)
            setattr(self.alpha_pre, "sequence_parallel", True)
            setattr(self.alpha_post, "sequence_parallel", True)
            setattr(self.bias, "sequence_parallel", True)

    def compute_mappings(self, x: Tensor) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        """Compute FP32 iHC ``(h_pre, h_post, None)`` matching DModel and SGLang PR #5."""
        if x.is_cuda and os.environ.get("MILES_DISABLE_IHC_COMPILE", "0") != "1":
            h_pre, h_post = _compiled_ihc_compute_mappings(
                x,
                self.mapping_proj.weight,
                self.alpha_pre,
                self.alpha_post,
                self.bias,
                self.n,
                self.hidden_size,
                self.norm_eps,
                self.compute_h_eps,
            )
            return h_pre, h_post, None
        s, b, _ = x.shape
        n = self.n
        x_flat = x.reshape(s * b, n * self.hidden_size).float()
        rsqrt = torch.rsqrt(x_flat.square().mean(dim=-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(x_flat, self.mapping_proj.weight.float()) * rsqrt
        h_pre = (
            torch.sigmoid(mixes[..., :n] * self.alpha_pre.float() + self.bias[:n].float())
            + self.compute_h_eps
        )
        h_post = 2.0 * torch.sigmoid(
            mixes[..., n:] * self.alpha_post.float() + self.bias[n:].float()
        )
        return h_pre.view(s, b, n), h_post.view(s, b, n), None

    def aggregate(self, x: Tensor, h_pre: Tensor, out: Optional[Tensor] = None) -> Tensor:
        if out is not None:
            return _IHCAggregateInto.apply(x, h_pre, out)
        if x.is_cuda and os.environ.get("MILES_DISABLE_IHC_COMPILE", "0") != "1":
            return _compiled_ihc_aggregate(x, h_pre, self.n, self.hidden_size)
        s, b, _ = x.shape
        C = self.hidden_size
        x_streams = x.view(s, b, self.n, C).float()
        return torch.sum(h_pre.float().unsqueeze(-1) * x_streams, dim=2).to(x.dtype)

    def _apply_h_post(self, x: Tensor, h_post: Tensor) -> Tensor:
        if x.is_cuda and os.environ.get("MILES_DISABLE_IHC_COMPILE", "0") != "1":
            return _compiled_ihc_apply_h_post(x, h_post, self.n)
        n = self.n
        s, b, _ = h_post.shape
        if x.dim() == 1:
            C = x.shape[0]
            x_expanded = x.float().view(1, 1, 1, C).expand(s, b, 1, C)
        else:
            C = x.shape[-1]
            x_expanded = x.float().unsqueeze(2)
        result = (h_post.float().unsqueeze(-1) * x_expanded).to(x.dtype)
        return result.view(s, b, n * C)

    def apply_h_post(
        self,
        x_with_bias: Tuple[Tensor, Optional[Tensor]],
        h_post: Tensor,
        manager: Optional[object] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        x, bias = x_with_bias
        if manager is not None:
            from megatron.core.tensor_parallel.random import CheckpointWithoutOutput

            x_out = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(
                self._apply_h_post, x, h_post
            )
            bias_out = (
                CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(
                    self._apply_h_post, bias, h_post
                )
                if bias is not None
                else None
            )
            return x_out, bias_out
        return (
            self._apply_h_post(x, h_post),
            self._apply_h_post(bias, h_post) if bias is not None else None,
        )

    def apply_h_res(self, h_res: Optional[Tensor], residual: Tensor) -> Tensor:
        return residual

    def forward(
        self,
        hidden_states: Tensor,
        mhc_recompute_manager: Optional[object] = None,
        output_slot: Optional[object] = None,
    ) -> Tuple[Tensor, Optional[Tensor], Tensor, Tensor]:
        hs_for_mappings, hs_for_aggregate, hs_for_residual = BroadcastTensorFused.apply(
            hidden_states, self._fused_add_3_op
        )
        h_pre, h_post, h_res = self.compute_mappings(hs_for_mappings)
        if mhc_recompute_manager is not None:
            from megatron.core.tensor_parallel.random import CheckpointWithoutOutput

            aggregate_fn = (
                self.aggregate
                if output_slot is None
                else lambda x, h: self.aggregate(x, h, out=output_slot.writer)
            )
            aggregated = CheckpointWithoutOutput(
                ckpt_manager=mhc_recompute_manager, output_slot=output_slot
            ).checkpoint(aggregate_fn, hs_for_aggregate, h_pre)
        else:
            if output_slot is not None:
                raise ValueError("fixed mHC outputs require an mHC recompute manager")
            aggregated = self.aggregate(hs_for_aggregate, h_pre)
        return aggregated, h_res, h_post, hs_for_residual

    @staticmethod
    def input_expand(x: Tensor, n: int) -> Tensor:
        return HyperConnectionModule.input_expand(x, n)

    @staticmethod
    def output_contract(x: Tensor, n: int) -> Tensor:
        return HyperConnectionModule.output_contract(x, n)

    def _post_bda_impl(
        self,
        original_residual: Tensor,
        h_post: Tensor,
        x: Tensor,
        bias: Optional[Tensor],
        dropout_prob: float,
        training: bool,
    ) -> Tensor:
        out = x + bias if bias is not None else x
        if (
            original_residual.is_cuda
            and not (dropout_prob > 0.0 and training)
            and os.environ.get("MILES_DISABLE_IHC_COMPILE", "0") != "1"
        ):
            return _compiled_ihc_post_bda(original_residual, h_post, out, self.n, self.hidden_size)
        s, b, _ = original_residual.shape
        C = self.hidden_size
        expanded = h_post.float().unsqueeze(-1) * out.float().unsqueeze(2)
        if dropout_prob > 0.0 and training:
            expanded = F.dropout(expanded, p=dropout_prob, training=True)
        res = original_residual.view(s, b, self.n, C).float() + expanded
        return res.to(original_residual.dtype).view(s, b, self.n * C)

    def fused_h_res_h_post_bda(
        self,
        h_res: Optional[Tensor],
        original_residual: Tensor,
        h_post: Tensor,
        layer_output_with_bias: Tuple[Tensor, Optional[Tensor]],
        dropout_prob: float,
        training: bool,
        fused: bool,
        manager: Optional[object] = None,
    ) -> Tensor:
        del h_res, fused
        x, bias = layer_output_with_bias
        if manager is not None and not (dropout_prob > 0.0 and training):
            from megatron.core.tensor_parallel.random import CheckpointWithoutOutput

            expanded = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(
                self._apply_h_post, x + bias if bias is not None else x, h_post
            )
            return (original_residual.float() + expanded.float()).to(original_residual.dtype)
        return self._post_bda_impl(original_residual, h_post, x, bias, dropout_prob, training)


def replace_with_identity_hyper_connection(block_spec):
    """Swap HyperConnectionModule entries in a TransformerBlockSubmodules spec to iHC."""
    ihc_spec = ModuleSpec(module=IdentityHyperConnectionModule)
    for layer_spec in getattr(block_spec, "layer_specs", []):
        submodules = getattr(layer_spec, "submodules", None)
        if submodules is None:
            continue
        if getattr(submodules, "self_attention_hyper_connection", None) is not None:
            submodules.self_attention_hyper_connection = ihc_spec
        if getattr(submodules, "mlp_hyper_connection", None) is not None:
            submodules.mlp_hyper_connection = ihc_spec
    return block_spec
