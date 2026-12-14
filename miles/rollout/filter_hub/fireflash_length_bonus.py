"""FireFlash concise-solution length bonus and all-pass length-spread group filter."""

from __future__ import annotations

import hashlib
import logging
import math
import struct
from collections.abc import Sequence
from typing import Any

from miles.rollout.filter_hub.base_types import FilterOutput, iter_samples
from miles.rollout.filter_hub.common_filters import apply_reward_nonzero_std_filter
from miles.utils.types import Sample

__all__ = [
    "FIREFLASH_DYNAMIC_FILTER_PATH",
    "PASS_THRESHOLD",
    "apply_fireflash_dynamic_filter",
    "sample_trainable_tokens",
    "shape_rewards_with_fireflash",
    "validate_fireflash_args",
]

logger = logging.getLogger(__name__)

PASS_THRESHOLD = 1.0 - 1e-6
FIREFLASH_DYNAMIC_FILTER_PATH = "miles.rollout.filter_hub.fireflash_length_bonus.apply_fireflash_dynamic_filter"
_AUTO_UPGRADE_FILTER_PATHS = frozenset(
    {
        None,
        "miles.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std",
        "miles.rollout.filter_hub.common_filters.apply_reward_nonzero_std_filter",
    }
)


def sample_trainable_tokens(sample: Sample) -> int:
    """Count trainable generated tokens on one sample, excluding removed samples."""
    return 0 if sample.remove_sample else int(sample.effective_response_length)


def _deterministic_unit_float(*parts: object) -> float:
    digest = hashlib.blake2b(repr(parts).encode("utf-8"), digest_size=8).digest()
    return struct.unpack(">Q", digest)[0] / float(1 << 64)


def shape_rewards_with_fireflash(
    args: Any,
    samples: Sequence[Sample],
    raw_rewards: Sequence[float],
    group_segments: Sequence[Sequence[int]],
) -> list[float]:
    """Apply optional FireFlash success offset and relative concise-length bonus per rollout."""
    from miles.ray.rollout.train_data_conversion import group_rollout_segments

    alpha = float(getattr(args, "fireflash_length_bonus_max", 0.0) or 0.0)
    use_offset = bool(getattr(args, "fireflash_success_offset", False))
    if alpha <= 0.0 and not use_offset:
        return list(raw_rewards)

    shaped = list(raw_rewards)
    for prompt_segments in group_segments:
        rollouts = [
            (rows, reward, sum(sample_trainable_tokens(samples[i]) for i in rows))
            for _, rows, reward in group_rollout_segments(samples, prompt_segments, raw_rewards)
        ]
        pass_lengths = [length for _, reward, length in rollouts if reward >= PASS_THRESHOLD]
        mean_pass_len = (sum(pass_lengths) / len(pass_lengths)) if len(pass_lengths) >= 2 else 0.0

        for rows, reward, length in rollouts:
            is_pass = reward >= PASS_THRESHOLD
            base = (1.5 if is_pass else (0.5 * reward if reward > 0.0 else reward)) if use_offset else reward
            bonus = 0.0
            if alpha > 0.0 and is_pass and len(pass_lengths) >= 2 and mean_pass_len > 0.0:
                bonus = alpha * max(0.0, min(1.0, (mean_pass_len - length) / mean_pass_len))
            for idx in rows:
                shaped[idx] = base + bonus

    return shaped


def apply_fireflash_dynamic_filter(args: Any, samples: list[Sample | list[Sample]], **kwargs) -> FilterOutput:
    """Keep mixed-reward groups, plus an optional deterministic fraction of length-diverse all-pass groups."""
    first = next(iter_samples(samples), None)
    if first is None:
        return FilterOutput(keep=False, reason="empty_group")

    base = apply_reward_nonzero_std_filter(args, samples, **kwargs)
    if base.keep:
        return base

    alpha = float(getattr(args, "fireflash_length_bonus_max", 0.0) or 0.0)
    keep_prob = float(getattr(args, "fireflash_all_pass_keep_prob", 0.0) or 0.0)
    len_ratio = float(getattr(args, "fireflash_all_pass_len_ratio", 1.25) or 1.25)
    if alpha <= 0.0 or keep_prob <= 0.0:
        return base

    by_rollout: dict[int | tuple[str, int], list[Sample]] = {}
    for ep_idx, item in enumerate(samples):
        for sample in item if isinstance(item, list) else (item,):
            key: int | tuple[str, int] = (
                sample.rollout_id
                if sample.rollout_id is not None
                else (sample.index if sample.index is not None else ("episode", ep_idx))
            )
            by_rollout.setdefault(key, []).append(sample)

    if len(by_rollout) < 2:
        return base

    rewards = [float(group[0].get_reward_value(args)) for group in by_rollout.values()]
    lengths = [sum(sample_trainable_tokens(s) for s in group) for group in by_rollout.values()]
    if (
        min(rewards) >= PASS_THRESHOLD
        and max(lengths) > min(lengths)
        and (max(lengths) / max(min(lengths), 1)) >= len_ratio
        and _deterministic_unit_float(getattr(args, "seed", 42), first.group_index, first.index, tuple(lengths))
        < keep_prob
    ):
        return FilterOutput(keep=True)

    return base


def validate_fireflash_args(args: Any) -> None:
    alpha = getattr(args, "fireflash_length_bonus_max", 0.0)
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError("--fireflash-length-bonus-max must be finite and non-negative")
    keep_prob = getattr(args, "fireflash_all_pass_keep_prob", 0.0)
    if not math.isfinite(keep_prob) or not (0.0 <= keep_prob <= 1.0):
        raise ValueError("--fireflash-all-pass-keep-prob must be finite and in [0, 1]")
    len_ratio = getattr(args, "fireflash_all_pass_len_ratio", 1.25)
    if not math.isfinite(len_ratio) or len_ratio < 1.0:
        raise ValueError("--fireflash-all-pass-len-ratio must be finite and >= 1.0")
    if keep_prob > 0.0 and alpha <= 0.0:
        raise ValueError("--fireflash-all-pass-keep-prob > 0 requires --fireflash-length-bonus-max > 0")
    if keep_prob > 0.0:
        current_filter = getattr(args, "dynamic_sampling_filter_path", None)
        if current_filter in _AUTO_UPGRADE_FILTER_PATHS:
            logger.info(
                "--fireflash-all-pass-keep-prob=%s enabled: replacing --dynamic-sampling-filter-path (%r -> %r)",
                keep_prob,
                current_filter,
                FIREFLASH_DYNAMIC_FILTER_PATH,
            )
            args.dynamic_sampling_filter_path = FIREFLASH_DYNAMIC_FILTER_PATH
