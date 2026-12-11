"""Kimi K2-style rollout temperature control (step-based decay + optional entropy guard)."""

from __future__ import annotations

import math


def compute_rollout_temperature(
    args,
    step: int | None = None,
    *,
    observed_entropy: float | None = None,
) -> float:
    """Compute effective rollout sampling temperature for ``step``.

    Supports:
    - ``rollout_temperature_schedule`` in ``{"none", "linear", "cosine"}``
    - Warmup plateau at ``rollout_temperature`` for ``step < decay_start``
    - Smooth decay to ``rollout_temperature_end`` over ``[decay_start, decay_end]``
    - Optional entropy floor (``rollout_temperature_min_entropy``): if observed
      token entropy drops below the floor, nudge temperature back up toward
      ``rollout_temperature`` to prevent premature policy collapse.
    """
    t_start = float(getattr(args, "rollout_temperature", 1.0))
    schedule = str(getattr(args, "rollout_temperature_schedule", "none") or "none").lower()
    if schedule == "none" or step is None:
        return t_start

    t_end = getattr(args, "rollout_temperature_end", None)
    if t_end is None:
        return t_start
    t_end = float(t_end)

    decay_start = int(getattr(args, "rollout_temperature_decay_start_step", 0) or 0)
    decay_end = getattr(args, "rollout_temperature_decay_end_step", None)
    if decay_end is None:
        decay_end = int(getattr(args, "num_rollout", 0) or 0)
    decay_end = int(decay_end)

    if step <= decay_start or decay_end <= decay_start:
        temp = t_start
    elif step >= decay_end:
        temp = t_end
    else:
        progress = (step - decay_start) / float(decay_end - decay_start)
        if schedule == "linear":
            temp = t_start + (t_end - t_start) * progress
        elif schedule == "cosine":
            temp = t_end + 0.5 * (t_start - t_end) * (1.0 + math.cos(math.pi * progress))
        else:
            raise ValueError(f"Unsupported rollout_temperature_schedule: {schedule!r}")

    min_entropy = getattr(args, "rollout_temperature_min_entropy", None)
    if min_entropy is not None and observed_entropy is not None and observed_entropy < float(min_entropy):
        boost = float(getattr(args, "rollout_temperature_entropy_boost", 0.05) or 0.05)
        low, high = min(t_start, t_end), max(t_start, t_end)
        temp = min(high, max(low, temp + boost))

    return round(temp, 6)
