"""Custom Megatron model provider for HY4-Flash: installs Engram n-gram hash hooks on GPTModel."""

from __future__ import annotations

import logging
from typing import Optional

import torch
from megatron.core.models.gpt import GPTModel

from miles_plugins.models.hy_v4_flash.hyper_connection import (
    HYV4FlashEngramHyperConnection,
    clear_engram_batch,
    publish_engram_batch,
)

logger = logging.getLogger(__name__)


def _compute_engram_hashes_for_layer(
    input_ids: torch.Tensor,
    lookup_table: torch.Tensor,
    primes_2d: list[list[int]],
    pad_token_id: int = 120002,
    seed: int = 1234,
) -> torch.Tensor:
    """Compute `[S, B, n_heads]` int64 Engram hash indices matching HY4-Flash's rolling XOR hash."""
    # input_ids: [B, S] -> transpose to [S, B] for Megatron sequence-first layout
    if input_ids.dim() == 2:
        ids_sb = input_ids.transpose(0, 1).contiguous()
    else:
        ids_sb = input_ids.unsqueeze(-1)
    s, b = ids_sb.shape
    device = ids_sb.device
    flat = ids_sb.reshape(-1).clamp(min=0, max=max(lookup_table.numel() - 1, 0)).to(torch.long)
    compressed = lookup_table[flat].reshape(s, b) if lookup_table.numel() > 0 else flat.reshape(s, b)

    # Shifts for n-gram up to 3 (current, prev-1, prev-2)
    prev1 = torch.cat([torch.full((1, b), pad_token_id, device=device, dtype=compressed.dtype), compressed[:-1]], dim=0)
    prev2 = torch.cat([torch.full((2, b), pad_token_id, device=device, dtype=compressed.dtype), compressed[:-2]], dim=0)

    n_heads_per_order = len(primes_2d[0])
    all_cols = []
    offset = 0
    for order_idx, primes in enumerate(primes_2d):
        # order_idx=0 -> bigram (t, t-1); order_idx=1 -> trigram (t, t-1, t-2)
        for h_idx, prime in enumerate(primes):
            m0 = (seed * 1315423911 + (order_idx * n_heads_per_order + h_idx) * 2654435761 + 1) & 0x7FFFFFFF
            m1 = (m0 * 1103515245 + 12345) & 0x7FFFFFFF
            rolling = (compressed * m0) ^ (prev1 * m1)
            if order_idx == 1:
                m2 = (m1 * 1103515245 + 12345) & 0x7FFFFFFF
                rolling = rolling ^ (prev2 * m2)
            col = torch.remainder(rolling, prime) + offset
            all_cols.append(col)
            offset += prime

    hashes = torch.stack(all_cols, dim=-1)  # [S, B, total_heads]
    no_hash = ids_sb == pad_token_id
    return hashes.masked_fill(no_hash.unsqueeze(-1), -1)


def _install_engram_context_hooks(model: GPTModel, text_config=None) -> None:
    engram_modules: dict[int, HYV4FlashEngramHyperConnection] = {}
    for _, module in model.named_modules():
        if isinstance(module, HYV4FlashEngramHyperConnection):
            engram_modules[module.layer_id] = module
    if not engram_modules:
        return

    vocab_sizes_map = getattr(text_config, "engram_layer_head_vocab_sizes", None) or {}
    pad_token_id = getattr(text_config, "engram_pad_id", 120002)
    seed = getattr(text_config, "engram_embed_random_seed", 1234)

    def pre_hook(_module, args, kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if input_ids is None:
            publish_engram_batch(None)
            return
        layer_hashes: dict[int, torch.Tensor] = {}
        for layer_id, mod in engram_modules.items():
            # config uses 1-indexed keys ("2", "12", "22", "32")
            primes_2d = vocab_sizes_map.get(str(layer_id + 1)) or vocab_sizes_map.get(layer_id + 1)
            if primes_2d is None:
                continue
            layer_hashes[layer_id] = _compute_engram_hashes_for_layer(
                input_ids,
                mod.engram_layer.lookup_table,
                primes_2d,
                pad_token_id=pad_token_id,
                seed=seed,
            )
        publish_engram_batch(layer_hashes)

    def post_hook(_module, _args, _output):
        clear_engram_batch()

    model.register_forward_pre_hook(pre_hook, with_kwargs=True)
    model.register_forward_hook(post_hook)
    logger.info("HY4-Flash Engram hooks installed for layers %s", sorted(engram_modules))


def get_hy_v4_flash_model_provider(pre_process: bool = True, post_process: bool = True, vp_stage: Optional[int] = None):
    from megatron.training import get_args
    from miles.backends.megatron_utils.model_provider import get_model_provider_func
    from miles.utils.hf_utils.config import load_hf_config

    args = get_args()
    saved = args.custom_model_provider_path
    args.custom_model_provider_path = None
    try:
        base_provider = get_model_provider_func(args)
    finally:
        args.custom_model_provider_path = saved

    model = base_provider(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
    text_config = None
    if getattr(args, "hf_checkpoint", None):
        hf_cfg = load_hf_config(args.hf_checkpoint)
        text_config = getattr(hf_cfg, "text_config", hf_cfg)
    _install_engram_context_hooks(model, text_config=text_config)
    return model
