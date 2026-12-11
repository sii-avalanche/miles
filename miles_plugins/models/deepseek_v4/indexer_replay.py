"""Connect Megatron CompressedSparseAttention to miles rollout indexer replay queues."""

from __future__ import annotations

import torch
from megatron.core.transformer.experimental_attention_variant.csa import CompressedSparseAttention

from miles.utils.replay_base import indexer_replay_manager


def _canonical_sort_topk(indices: torch.Tensor) -> torch.Tensor:
    sentinel = torch.iinfo(indices.dtype).max
    sort_key = torch.where(indices < 0, sentinel, indices)
    return indices.gather(-1, torch.argsort(sort_key, dim=-1, stable=True))


def install_csa_replay(models, ratios) -> None:
    """Attach ``replay_compressed_selection`` hooks to C4 ``CompressedSparseAttention`` modules."""
    layers = [i + 1 for i, ratio in enumerate(ratios) if ratio == 4]
    streams = {layer: stream for stream, layer in enumerate(layers)}

    def bind(queue):
        def select(natural: torch.Tensor | None = None) -> torch.Tensor | None:
            if not indexer_replay_manager.enabled or indexer_replay_manager.stage == "fallthrough":
                return natural
            if natural is None and indexer_replay_manager.enable_check_replay_result:
                return None
            stage = indexer_replay_manager.stage
            if stage == "replay_forward":
                selected = queue.pop_forward()
            elif stage == "replay_backward":
                selected = queue.pop_backward()
            else:
                raise RuntimeError(f"Unexpected rollout indexer stage {stage!r}")
            selected = _canonical_sort_topk(selected)
            if natural is not None:
                selected = selected.to(device=natural.device, dtype=natural.dtype)
                if selected.shape != natural.shape:
                    raise ValueError(f"Indexer replay shape mismatch: {selected.shape} vs {natural.shape}")
                if indexer_replay_manager.enable_check_replay_result:
                    indexer_replay_manager.check_replay_result(
                        lambda _s, _k: natural, natural, natural.shape[-1], selected
                    )
            return selected

        return select

    for model in models:
        for module in model.modules():
            if isinstance(module, CompressedSparseAttention) and module.indexer is not None:
                stream = streams[module.layer_number]
                queue = indexer_replay_manager.create_replay(stream_idx=stream)
                module.replay_compressed_selection = bind(queue)
