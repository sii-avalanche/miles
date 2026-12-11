import math

import torch


def turn_reward_anneal_scale(
    *,
    rollout_id: int | None,
    start_step: int = 0,
    end_step: int | None = None,
) -> float:
    """Linearly anneal turn-credit strength from 1.0 to 0.0 over [start_step, end_step]."""
    if end_step is None or rollout_id is None or rollout_id <= start_step:
        return 1.0
    if rollout_id >= end_step:
        return 0.0
    return 1.0 - (rollout_id - start_step) / (end_step - start_step)


def _normalize_span_lengths(
    weights: torch.Tensor,
    active: torch.Tensor,
    *,
    mode: str,
    length_ref: float,
) -> torch.Tensor:
    if mode == "none" or weights.numel() == 0:
        return weights
    flat_w = weights.reshape(-1)
    flat_active = active.reshape(-1)
    effective = torch.where(flat_active, flat_w, torch.zeros_like(flat_w))
    _, inverse, counts = torch.unique_consecutive(effective, return_inverse=True, return_counts=True)
    span_lens = counts[inverse]
    needs_scale = (effective != 0) & (span_lens > length_ref)
    ratio = length_ref / span_lens.clamp_min(1).to(dtype=flat_w.dtype)
    scale = ratio if mode == "inv" else torch.sqrt(ratio)
    out = torch.where(needs_scale, flat_w * scale, flat_w)
    return out.reshape_as(weights)


def shape_turn_weights(
    weights: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    length_norm: str = "none",
    length_ref: float = 256.0,
    center: bool = False,
    l1_cap: float | None = None,
    anneal_scale: float = 1.0,
) -> torch.Tensor:
    """Shape full-response turn weights before CP slicing so every CP rank sees identical statistics."""
    w = torch.as_tensor(weights, dtype=torch.float32)
    mask = torch.as_tensor(loss_mask, device=w.device)
    if w.shape != mask.shape:
        raise ValueError(f"Turn credit shape {tuple(w.shape)} must match loss mask shape {tuple(mask.shape)}")

    active = mask > 0
    if anneal_scale == 0.0 or not bool(active.any()):
        return torch.zeros_like(w)

    shaped = torch.where(active, w, torch.zeros_like(w))
    if anneal_scale != 1.0:
        shaped = shaped * float(anneal_scale)

    if length_norm != "none":
        shaped = _normalize_span_lengths(shaped, active, mode=length_norm, length_ref=length_ref)

    if center:
        mean = shaped[active].mean()
        shaped = torch.where(active, shaped - mean, torch.zeros_like(shaped))

    if l1_cap is not None:
        mean_abs = float(shaped[active].abs().mean().item())
        if mean_abs > l1_cap:
            shaped = shaped * (l1_cap / mean_abs)

    return shaped


def combine_turn_advantages(
    advantages: torch.Tensor,
    local_weights: torch.Tensor,
    *,
    mode: str = "multiplicative",
) -> torch.Tensor:
    """Apply shaped local turn weights to outcome advantages."""
    w = local_weights.to(advantages)
    if mode == "multiplicative":
        return torch.where(advantages > 0, 1.0 + w, 1.0 - w) * advantages
    if mode == "additive":
        return advantages + w
    if mode == "additive_no_zero_pos":
        effective_w = torch.where(advantages == 0, w.clamp_max(0.0), w)
        return advantages + effective_w
    raise ValueError(f"Unsupported turn_reward_mode: {mode!r}")


def validate_turn_credit_args(args) -> None:
    if args.turn_reward_length_ref <= 0:
        raise ValueError("--turn-reward-length-ref must be positive")
    if args.turn_reward_l1_cap is not None and args.turn_reward_l1_cap <= 0:
        raise ValueError("--turn-reward-l1-cap must be positive")
    if args.turn_reward_anneal_start_step < 0:
        raise ValueError("--turn-reward-anneal-start-step must be non-negative")
    if (
        args.turn_reward_anneal_end_step is not None
        and args.turn_reward_anneal_end_step <= args.turn_reward_anneal_start_step
    ):
        raise ValueError("--turn-reward-anneal-end-step must be greater than --turn-reward-anneal-start-step")
