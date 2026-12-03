import math
from collections.abc import Sequence

import torch


def redistribute_group_advantages_gar(
    advantages: torch.Tensor,
    quality_factors: Sequence[float | None],
    *,
    factor_min: float = 0.25,
    factor_max: float = 2.0,
) -> torch.Tensor:
    """Sum-preserving Groupwise Advantage Redistribution (GAR) over positive-advantage rollouts."""
    if advantages.ndim != 1 or len(quality_factors) != int(advantages.numel()):
        raise ValueError("GAR requires 1D per-rollout advantages matching quality_factors length")

    pos_indices = [i for i, adv in enumerate(advantages.tolist()) if adv > 0.0]
    if len(pos_indices) < 2:
        return advantages

    has_signal = False
    clamped: dict[int, float] = {}
    for i in pos_indices:
        raw = quality_factors[i]
        if raw is None or not math.isfinite(raw) or raw <= 0.0:
            clamped[i] = 1.0
        else:
            has_signal = True
            clamped[i] = min(max(float(raw), factor_min), factor_max)

    if not has_signal:
        return advantages

    adv_list = advantages.tolist()
    pos_sum = sum(adv_list[i] for i in pos_indices)
    weighted_sum = sum(clamped[i] * adv_list[i] for i in pos_indices)
    if not math.isfinite(weighted_sum) or weighted_sum <= 0.0:
        return advantages

    lam = pos_sum / weighted_sum
    out = advantages.clone()
    for i in pos_indices:
        out[i] = lam * clamped[i] * advantages[i]
    return out


def resolve_gar_reward_and_factor(
    audited_score: float,
    base_score: float | None,
) -> tuple[float, float | None]:
    """Split an audited group reward into binary/base GRPO reward and a positive GAR quality factor.

    When base_score > 0 and audited_score > 0, preserves base_score for GRPO pass/fail grouping
    and passes audited_score / base_score as the GAR quality factor. When audited_score <= 0
    on a passing base_score (confirmed reward hack), returns 0.0 so GRPO penalizes it as a failure.
    """
    if base_score is None or not math.isfinite(base_score) or not math.isfinite(audited_score):
        return float(audited_score), None
    if base_score > 0.0:
        if audited_score <= 0.0:
            return 0.0, None
        return float(base_score), float(audited_score / base_score)
    return float(audited_score), None


def validate_gar_args(args) -> None:
    if args.gar_factor_min <= 0 or args.gar_factor_max < args.gar_factor_min:
        raise ValueError("--gar-factor-min must be positive and <= --gar-factor-max")
