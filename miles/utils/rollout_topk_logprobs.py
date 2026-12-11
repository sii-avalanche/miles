"""Rollout top-k logprobs: the sampler's candidate log-probs recorded for each generated token.

``--rollout-top-logprobs-num`` sets the width of ``Sample.rollout_topk_token_ids`` /
``rollout_topk_log_probs``; it records the sampling distribution and does not change it.
``arguments.py`` derives ``rollout_sampling_logprobs_mode`` from the rollout filters: ``selected`` reads
``output_top_logprobs``, the top-K of the full-vocabulary distribution (unfiltered sampling);
``support`` reads ``output_token_sampling_logprobs`` over the whole realized support (filtered
sampling). ``Sample.rollout_sampling_mask`` is the separate support record of sampling-support replay.
"""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np


class SparseTopkCandidates:
    """Memory-compact 2D `[response_length, k]` candidate array storing only generated rows.

    In multi-turn agent trajectories, 85%-93% of `response_length` is non-generated tool/environment
    observation tokens whose candidate rows are pure padding (`-1` for token IDs, `-inf` for log-probs).
    Storing a shared `row_map` (`[response_length] int32`, `-1` on non-generated positions, `0..G-1` on
    generated positions) plus `values` (`[G, k]`) eliminates 85%-93% of Score Centering host RAM and
    Ray Object Store `/dev/shm` usage while keeping pure NumPy buffers for Ray zero-copy mmap.
    """

    __slots__ = ("length", "width", "fill_value", "row_map", "values")

    def __init__(
        self,
        *,
        length: int,
        width: int,
        fill_value: int | float,
        row_map: np.ndarray,
        values: np.ndarray,
    ) -> None:
        self.length = int(length)
        self.width = int(width)
        self.fill_value = fill_value
        self.row_map = row_map
        self.values = values

    @property
    def ndim(self) -> int:
        return 2

    @property
    def shape(self) -> tuple[int, int]:
        return (self.length, self.width)

    @property
    def dtype(self) -> np.dtype:
        return self.values.dtype

    @property
    def nbytes(self) -> int:
        return int(self.row_map.nbytes + self.values.nbytes)

    def __len__(self) -> int:
        return self.length

    def to_dense(self) -> np.ndarray:
        out = np.full((self.length, self.width), self.fill_value, dtype=self.values.dtype)
        valid = self.row_map >= 0
        if np.any(valid):
            out[valid] = self.values[self.row_map[valid]]
        return out

    def pad_width(self, target_width: int) -> "SparseTopkCandidates":
        target_width = int(target_width)
        if target_width < self.width:
            raise ValueError(f"Cannot shrink SparseTopkCandidates width from {self.width} to {target_width}")
        if target_width == self.width:
            return self
        rows = int(self.values.shape[0])
        padded = np.full((rows, target_width), self.fill_value, dtype=self.values.dtype)
        if rows > 0 and self.width > 0:
            padded[:, : self.width] = self.values
        return SparseTopkCandidates(
            length=self.length,
            width=target_width,
            fill_value=self.fill_value,
            row_map=self.row_map,
            values=padded,
        )

    def slice_torch(self, indices: Any, *, dtype: Any = None):
        import torch

        idx_t = torch.as_tensor(indices, dtype=torch.long)
        rmap_t = torch.as_tensor(self.row_map)[idx_t]
        val_t = torch.as_tensor(self.values)
        target_dtype = dtype if dtype is not None else val_t.dtype
        out = torch.full((idx_t.numel(), self.width), self.fill_value, dtype=target_dtype)
        valid = rmap_t >= 0
        if bool(valid.any()):
            picked = val_t[rmap_t[valid].long()]
            out[valid] = picked.to(target_dtype) if picked.dtype != target_dtype else picked
        return out

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, slice) and item.step in (None, 1):
            new_rmap = self.row_map[item]
            valid = new_rmap >= 0
            if np.any(valid):
                min_idx = int(new_rmap[valid].min())
                max_idx = int(new_rmap[valid].max())
                if min_idx > 0:
                    adj_rmap = new_rmap.copy()
                    adj_rmap[valid] -= min_idx
                    new_rmap = adj_rmap
                new_vals = self.values[min_idx : max_idx + 1]
            else:
                new_vals = self.values[:0]
            return SparseTopkCandidates(
                length=int(new_rmap.shape[0]),
                width=self.width,
                fill_value=self.fill_value,
                row_map=new_rmap,
                values=new_vals,
            )
        return self.to_dense()[item]


def validate_rollout_topk_logprobs_args(args: Any) -> None:
    """Reject rollout top-k logprobs settings whose recorded candidates cannot match the sampler."""
    k = args.rollout_top_logprobs_num
    if k < 0:
        raise ValueError(f"--rollout-top-logprobs-num must be non-negative, got {k}")
    if not k:
        return
    if args.rollout_sampling_logprobs_mode == "support" and k < args.rollout_top_k:
        raise ValueError(
            "Filtered rollout sampling requires --rollout-top-logprobs-num >= --rollout-top-k "
            "so the recorded candidates can hold the whole sampling support"
        )
    opd_student_top_k = args.use_opd and args.opd_log_prob_top_k > 0 and args.opd_top_k_strategy != "only-teacher"
    if opd_student_top_k:
        raise ValueError("--rollout-top-logprobs-num cannot be combined with OPD student top-k log-probs")


def validate_rollout_topk_logprobs_sampling(
    sampling: Mapping[str, Any], *, temperature: float, candidate_count: int
) -> None:
    """Require per-call sampling whose distribution the recorded candidates describe.

    Top-p/top-k bounds are checked by the rollout args and sampling-support replay;
    this adds what recorded candidates need on top of them.
    """
    if sampling.get("temperature", temperature) != temperature or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            "Rollout top-k logprobs collection requires the same positive rollout temperature on every generation call"
        )
    if sampling.get("top_k", -1) > candidate_count:
        raise ValueError(
            "Rollout top-k logprobs collection requires top_k <= --rollout-top-logprobs-num to hold the whole support"
        )
    if sampling.get("min_p", 0.0) != 0.0:
        raise ValueError("Rollout top-k logprobs collection requires min_p=0.0")
    for key in ("json_schema", "regex", "ebnf", "structural_tag", "custom_logit_processor", "logit_bias"):
        if sampling.get(key):
            raise ValueError(f"Rollout top-k logprobs collection does not support constrained/custom sampling ({key})")
    response_format = sampling.get("response_format")
    if response_format and (not isinstance(response_format, Mapping) or response_format.get("type", "text") != "text"):
        raise ValueError("Rollout top-k logprobs collection does not support constrained response_format")
    tool_choice = sampling.get("tool_choice", "auto")
    if tool_choice not in (None, "auto", "none"):
        raise ValueError("Rollout top-k logprobs collection does not support constrained tool_choice")
    if tool_choice != "none" and any(tool.get("function", {}).get("strict") for tool in sampling.get("tools") or []):
        raise ValueError("Rollout top-k logprobs collection does not support strict tool schemas")
