import logging
import os
from typing import Any

import numpy as np
import torch

from miles.ray.rollout.gar import redistribute_group_advantages_gar
from miles.rollout.generate_utils.rollout_topk_logprobs import validate_rollout_topk_logprobs_sample
from miles.utils import object_store
from miles.utils.dp_schedule import build_dp_schedule, has_full_schedule_config
from miles.utils.lora.utils import is_multi_lora_enabled
from miles.utils.object_store import ValueSpec
from miles.utils.rollout_topk_logprobs import SparseTopkCandidates
from miles.utils.routed_experts import resolve_routed_experts
from miles.utils.sample_replay_spool import materialize_samples_replay_batch
from miles.utils.seqlen_balancing import get_seqlen_balanced_partitions
from miles.utils.timer import Timer
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

ROLLOUT_DATA_TENSOR_DTYPES = {
    "tokens": "int32",
    "target_tokens": "int32",
    "loss_masks": "int32",
    "rollout_log_probs": "float32",
    "rollout_topk_token_ids": "int32",
    "rollout_topk_lengths": "int32",
    "rollout_topk_log_probs": "float32",
    "rollout_sampling_mask_ids": "int32",
    "rollout_sampling_mask_offsets": "int64",
    "teacher_log_probs": "float32",
    "turn_advantage_weights": "float32",
    "opd_reverse_kl": "float32",
    "rollout_routed_experts": "int32",
    "rollout_indexer_topk": "int32",
}

ROLLOUT_DATA_VALUE_SPEC: dict[str, ValueSpec] = {
    **{field: ValueSpec(codec="typed_ragged") for field in ROLLOUT_DATA_TENSOR_DTYPES},
    "partition": ValueSpec(codec="ndarray", dtype="int64"),
    "seq_witness_ids": ValueSpec(codec="ndarray", dtype="int64"),
    "response_lengths": ValueSpec(codec="ndarray", dtype="int64"),
    "rewards": ValueSpec(codec="ndarray", dtype="float32"),
    "truncated": ValueSpec(codec="ndarray", dtype="int64"),
    "round_number": ValueSpec(codec="ndarray", dtype="int64"),
    "sample_indices": ValueSpec(codec="ndarray", dtype="int64"),
    "rollout_ids": ValueSpec(codec="ndarray", dtype="int64"),
    "rollout_mask_sums": ValueSpec(codec="ndarray", dtype="int64"),
    "rollout_temperatures": ValueSpec(codec="ndarray", dtype="float32"),
    "multimodal_train_inputs": ValueSpec(codec="ragged_tensor_dict"),
    "prompt": ValueSpec(codec="msgpack_ragged"),
    "metadata": ValueSpec(codec="msgpack_ragged"),
    "weight_versions": ValueSpec(codec="msgpack_ragged"),
    "rollout_indexer_refs": ValueSpec(codec="msgpack_ragged"),
    "raw_reward": ValueSpec(codec="auto"),
    "total_lengths": ValueSpec(codec="auto"),
    "dynamic_global_batch_size": ValueSpec(codec="auto"),
    "num_microbatches": ValueSpec(codec="auto"),
    "micro_batch_indices": ValueSpec(codec="auto"),
    "num_rollouts": ValueSpec(codec="auto"),
}


def _extract_sample_temperature(sample: Sample) -> float | None:
    temp = getattr(sample, "sampling_temperature", None)
    if temp is None and isinstance(sample.metadata, dict):
        temp = sample.metadata.get("sampling_temperature")
    if isinstance(temp, (int, float)) and not isinstance(temp, bool):
        return float(temp)
    return None


def _turn_weights(sample: Sample) -> list[float]:
    offsets = sample.turn_advantage_offsets
    if offsets is None:
        return [0.0] * sample.response_length
    if len(offsets) != sample.response_length:
        raise ValueError("Turn credit must align with the complete response")
    return list(offsets)


def convert_samples_to_train_data(
    args,
    samples: list[Sample] | list[list[Sample]],
    metadata: dict[str, Any],
    custom_convert_samples_to_train_data_func,
    custom_reward_post_process_func,
):
    """
    Convert inference generated samples to training data.
    """
    if (f := custom_convert_samples_to_train_data_func) is not None:
        return f(args, samples)

    raw_rewards, rewards = _post_process_rewards(
        args,
        samples,
        custom_reward_post_process_func=custom_reward_post_process_func,
        prompt_group_sizes=metadata.get("prompt_group_sizes"),
    )

    assert len(raw_rewards) == len(samples)
    assert len(rewards) == len(samples)

    use_ray_zero_copy = getattr(args, "object_store_backend", "ray") == "ray"

    train_data = {
        "tokens": [
            np.asarray(sample.tokens, dtype=np.int32) if use_ray_zero_copy else sample.tokens for sample in samples
        ],
        "response_lengths": [sample.response_length for sample in samples],
        # some reward model, e.g. remote rm, may return multiple rewards,
        # we could use key to select the reward.
        "rewards": rewards,
        "raw_reward": raw_rewards,
        "truncated": [1 if sample.status == Sample.Status.TRUNCATED else 0 for sample in samples],
        "sample_indices": [sample.index for sample in samples],
        "rollout_ids": [s.rollout_id if s.rollout_id is not None else s.index for s in samples],
    }

    # loss mask
    # TODO: compress the loss mask
    loss_masks = []
    max_response_len = getattr(args, "loss_mask_max_response_len", None)
    for sample in samples:
        # always instantiate loss_mask if not provided
        if sample.loss_mask is None:
            sample.loss_mask = [1] * sample.response_length

        assert (
            len(sample.loss_mask) == sample.response_length
        ), f"loss mask length {len(sample.loss_mask)} != response length {sample.response_length}"
        if sample.remove_sample:
            sample.loss_mask = [0] * sample.response_length
        loss_mask = sample.loss_mask
        if max_response_len is not None and sample.response_length > max_response_len:
            loss_mask = loss_mask[:max_response_len] + [0] * (sample.response_length - max_response_len)
        loss_masks.append(loss_mask)
    train_data["rollout_mask_sums"] = _compute_rollout_mask_sums(train_data["rollout_ids"], loss_masks)
    train_data["loss_masks"] = (
        [np.asarray(m, dtype=np.int32) for m in loss_masks] if use_ray_zero_copy else loss_masks
    )
    if any(s.turn_advantage_offsets is not None for s in samples):
        train_data["turn_advantage_weights"] = [
            np.asarray(_turn_weights(sample), dtype=np.float32) if use_ray_zero_copy else _turn_weights(sample)
            for sample in samples
        ]

    # overwriting the raw reward
    if samples[0].metadata and "raw_reward" in samples[0].metadata:
        train_data["raw_reward"] = [sample.metadata["raw_reward"] for sample in samples]

    # For rollout buffer
    if samples[0].metadata and "round_number" in samples[0].metadata:
        train_data["round_number"] = [sample.metadata["round_number"] for sample in samples]

    # Add rollout log probabilities for off-policy correction
    if samples[0].rollout_log_probs is not None:
        train_data["rollout_log_probs"] = [
            np.asarray(sample.rollout_log_probs, dtype=np.float32) if use_ray_zero_copy else sample.rollout_log_probs
            for sample in samples
        ]
    sample_temps = [_extract_sample_temperature(sample) for sample in samples]
    if any(temp is not None for temp in sample_temps):
        default_temp = float(getattr(args, "rollout_temperature", 1.0))
        train_data["rollout_temperatures"] = [
            temp if temp is not None else default_temp for temp in sample_temps
        ]

    # Materialize any per-sample GPFS spooled R3 & Score Centering arrays in parallel and immediately unlink spool files
    r3_batch, sc_ids_batch, sc_lps_batch = materialize_samples_replay_batch(samples, unlink=True)

    if k := args.rollout_top_logprobs_num:
        for idx_s, sample in enumerate(samples):
            for field_name, val_s in (
                ("rollout_topk_token_ids", sc_ids_batch[idx_s]),
                ("rollout_topk_log_probs", sc_lps_batch[idx_s]),
                ("rollout_log_probs", sample.rollout_log_probs),
            ):
                if val_s is None:
                    raise ValueError(
                        f"Rollout top-k logprobs collection requires {field_name}; "
                        f"sample_index={sample.index}. Custom rollout producers must record probabilities during generation."
                    )
        batch_width = max((int(sc_lps.shape[1]) for sc_lps in sc_lps_batch), default=k)
        if any(int(sc_ids.shape[1]) != batch_width for sc_ids in sc_ids_batch):
            sc_ids_batch = [
                sc_ids.pad_width(batch_width)
                if isinstance(sc_ids, SparseTopkCandidates)
                else (
                    sc_ids
                    if int(sc_ids.shape[1]) == batch_width
                    else np.pad(
                        np.asarray(sc_ids),
                        ((0, 0), (0, batch_width - int(sc_ids.shape[1]))),
                        constant_values=-1,
                    )
                )
                for sc_ids in sc_ids_batch
            ]
            sc_lps_batch = [
                sc_lps.pad_width(batch_width)
                if isinstance(sc_lps, SparseTopkCandidates)
                else (
                    sc_lps
                    if int(sc_lps.shape[1]) == batch_width
                    else np.pad(
                        np.asarray(sc_lps),
                        ((0, 0), (0, batch_width - int(sc_lps.shape[1]))),
                        constant_values=-np.inf,
                    )
                )
                for sc_lps in sc_lps_batch
            ]
        if args.ci_test:
            from dataclasses import replace as _dc_replace

            expected_k = batch_width if getattr(args, "rollout_sampling_logprobs_mode", "selected") == "support" else k
            for idx_s, sample in enumerate(samples):
                validate_rollout_topk_logprobs_sample(
                    _dc_replace(
                        sample,
                        rollout_topk_token_ids=sc_ids_batch[idx_s],
                        rollout_topk_log_probs=sc_lps_batch[idx_s],
                    ),
                    expected_k,
                )
        train_data["rollout_topk_token_ids"] = [
            (
                sc_ids
                if use_ray_zero_copy or not isinstance(sc_ids, SparseTopkCandidates)
                else sc_ids.to_dense()
            )
            for sc_ids in sc_ids_batch
        ]
        train_data["rollout_topk_log_probs"] = [
            (
                sc_lps
                if use_ray_zero_copy or not isinstance(sc_lps, SparseTopkCandidates)
                else sc_lps.to_dense()
            )
            for sc_lps in sc_lps_batch
        ]

    has_sampling_mask = any(sample.rollout_sampling_mask is not None for sample in samples)
    if has_sampling_mask:
        sampling_mask_ids = []
        sampling_mask_offsets = []
        for position, sample in enumerate(samples):
            sample.validate()
            if sample.rollout_sampling_mask is None:
                raise ValueError(
                    "sampling-mask data must be present for every training sample; "
                    f"missing at position={position}, sample_index={sample.index}, status={sample.status}"
                )
            ids, offsets = sample.rollout_sampling_mask._as_tensors()

            sampling_mask_ids.append(ids.numpy() if use_ray_zero_copy else ids)
            sampling_mask_offsets.append(offsets.numpy() if use_ray_zero_copy else offsets)

        train_data["rollout_sampling_mask_ids"] = sampling_mask_ids
        train_data["rollout_sampling_mask_offsets"] = sampling_mask_offsets
        if k and args.loss_type == "score_centering" and args.rollout_sampling_logprobs_mode == "support":
            _compact_candidate_ids(train_data, use_ray_zero_copy=use_ray_zero_copy)

    if r3_batch[0] is not None:
        if any(r is None for r in r3_batch):
            raise ValueError("Inconsistent batch: some samples carry rollout_routed_experts while others do not.")
        train_data["rollout_routed_experts"] = [
            resolve_routed_experts(
                r3_val,
                len(sample.tokens) - 1,
                args.num_layers,
                args.moe_router_topk,
                keep_compact=use_ray_zero_copy,
            )
            for sample, r3_val in zip(samples, r3_batch, strict=True)
        ]
    elif getattr(args, "use_rollout_routing_replay", False):
        raise ValueError(
            "--use-rollout-routing-replay is set but the rollout samples carry no "
            "rollout_routed_experts: the engine response meta_info lacked 'routed_experts'."
        )

    if getattr(samples[0], "rollout_indexer_refs", None) is not None:
        if any(getattr(s, "rollout_indexer_refs", None) is None for s in samples):
            raise ValueError("Inconsistent batch: some samples carry rollout_indexer_refs while others do not.")
        train_data["rollout_indexer_refs"] = [sample.rollout_indexer_refs for sample in samples]
    elif samples[0].rollout_indexer_topk is not None:
        replay_dir = os.environ.get("SGLANG_INDEXER_REPLAY_DIR", "").strip()
        max_sample_mb = int(os.environ.get("MILES_MAX_INLINE_INDEXER_TOPK_MB", "512"))
        max_batch_mb = int(os.environ.get("MILES_MAX_INLINE_INDEXER_TOPK_BATCH_MB", "2048"))
        if replay_dir:
            raise RuntimeError(
                f"SGLANG_INDEXER_REPLAY_DIR={replay_dir!r} is set, but rollout samples carry inline "
                "rollout_indexer_topk arrays instead of rollout_indexer_refs manifests. Refusing to serialize "
                "large inline indexer tensors into Ray Object Store."
            )
        total_bytes = 0
        for idx, sample in enumerate(samples):
            arr = sample.rollout_indexer_topk
            nbytes = int(arr.nbytes) if hasattr(arr, "nbytes") else int(arr.numel() * arr.element_size())
            total_bytes += nbytes
            if max_sample_mb > 0 and nbytes > max_sample_mb * 1024 * 1024:
                raise RuntimeError(
                    f"Sample {idx} inline rollout_indexer_topk is {nbytes / (1024 ** 2):.1f} MiB "
                    f"(len(tokens)={len(sample.tokens)}), exceeding MILES_MAX_INLINE_INDEXER_TOPK_MB={max_sample_mb}. "
                    "Configure SGLANG_INDEXER_REPLAY_DIR on shared GPFS so indexer selections are passed as "
                    "lightweight rollout_indexer_refs manifests instead of Ray Object Store payloads "
                    "(or raise MILES_MAX_INLINE_INDEXER_TOPK_MB if intentional)."
                )
        if max_batch_mb > 0 and total_bytes > max_batch_mb * 1024 * 1024:
            raise RuntimeError(
                f"Batch inline rollout_indexer_topk totals {total_bytes / (1024 ** 2):.1f} MiB across "
                f"{len(samples)} samples, exceeding MILES_MAX_INLINE_INDEXER_TOPK_BATCH_MB={max_batch_mb}. "
                "Configure SGLANG_INDEXER_REPLAY_DIR on shared GPFS to avoid Ray Object Store / Host RAM OOM."
            )
        train_data["rollout_indexer_topk"] = [sample.rollout_indexer_topk for sample in samples]
    elif getattr(args, "use_rollout_indexer_replay", False):
        raise ValueError(
            "--use-rollout-indexer-replay is set but the rollout samples carry neither "
            "rollout_indexer_refs nor rollout_indexer_topk: the engine response meta_info lacked 'indexer_topk'."
        )

    if samples[0].train_metadata is not None:
        train_data["metadata"] = [sample.train_metadata for sample in samples]

    if any(sample.multimodal_train_inputs is not None for sample in samples):
        train_data["multimodal_train_inputs"] = [sample.multimodal_train_inputs for sample in samples]

    if any(sample.weight_versions for sample in samples):
        train_data["weight_versions"] = [[call.to_dicts() for call in sample.weight_versions] for sample in samples]

    if samples[0].teacher_log_probs is not None:
        train_data["teacher_log_probs"] = [sample.teacher_log_probs for sample in samples]

    if (prompt_group_sizes := metadata.get("prompt_group_sizes")) is not None:
        train_data["prompt_group_sizes"] = prompt_group_sizes

    if samples[0].opd_reverse_kl is not None:
        train_data["opd_reverse_kl"] = [sample.opd_reverse_kl for sample in samples]

    x = metadata.get("dynamic_global_batch_size")
    assert args.use_dynamic_global_batch_size == (x is not None)
    if x is not None:
        train_data["dynamic_global_batch_size"] = x

    return train_data


def _compact_candidate_ids(data: dict, *, use_ray_zero_copy: bool = False) -> None:
    """Share ordered support IDs in training batches; preserve other producer layouts.

    Operates directly on `SparseTopkCandidates` `[G, W]` rows without materializing
    full `[response_length, W]` dense arrays across 500K-1M multi-turn trajectories.
    """
    lengths = []
    for raw_ids, raw_lps, support, offsets in zip(
        data["rollout_topk_token_ids"],
        data["rollout_topk_log_probs"],
        data["rollout_sampling_mask_ids"],
        data["rollout_sampling_mask_offsets"],
        strict=True,
    ):
        support_t, offsets_t = torch.as_tensor(support), torch.as_tensor(offsets)
        if (
            isinstance(raw_ids, SparseTopkCandidates)
            and isinstance(raw_lps, SparseTopkCandidates)
            and raw_ids.fill_value == -1
            and np.isneginf(raw_lps.fill_value)
            and raw_ids.shape == raw_lps.shape
            and raw_ids.length == offsets_t.numel() - 1
            and np.array_equal(raw_ids.row_map, raw_lps.row_map)
        ):
            resp_len, width = raw_ids.length, raw_ids.width
            count = torch.zeros(resp_len, dtype=torch.int32)
            gen_pos_np = np.flatnonzero(raw_ids.row_map >= 0)
            if gen_pos_np.size > 0:
                rmap_gen = raw_ids.row_map[gen_pos_np]
                ids_g = torch.as_tensor(raw_ids.values[rmap_gen])
                lps_g = torch.as_tensor(raw_lps.values[rmap_gen])
                gen_pos_t = torch.as_tensor(gen_pos_np, dtype=torch.long)
                valid_g = ids_g >= 0
                count_g = valid_g.sum(-1, dtype=torch.int32)
                columns = torch.arange(width)
                prefix_g = columns < count_g[:, None]
                if not torch.equal(valid_g, prefix_g) or not (ids_g[~prefix_g] == -1).all():
                    return
                mask_diffs_g = offsets_t[gen_pos_t + 1] - offsets_t[gen_pos_t]
                if not (count_g[count_g > 0] == mask_diffs_g[count_g > 0]).all():
                    return
                positions_g = offsets_t[gen_pos_t, None] + columns
                if not torch.equal(ids_g[prefix_g], support_t[positions_g[prefix_g]]):
                    return
                if not torch.isneginf(lps_g[count_g == 0]).all():
                    return
                count[gen_pos_t] = count_g
            lengths.append(count.numpy() if use_ray_zero_copy else count)
            continue

        dense = raw_ids.to_dense() if isinstance(raw_ids, SparseTopkCandidates) else raw_ids
        logps = raw_lps.to_dense() if isinstance(raw_lps, SparseTopkCandidates) else raw_lps
        dense, logps = torch.as_tensor(dense), torch.as_tensor(logps)
        if dense.ndim != 2 or dense.shape != logps.shape or dense.size(0) != offsets_t.numel() - 1:
            return
        valid = dense >= 0
        count = valid.sum(-1, dtype=torch.int32)
        columns = torch.arange(dense.size(1))
        prefix = columns < count[:, None]
        if not torch.equal(valid, prefix) or not (dense[~prefix] == -1).all():
            return
        if not (count[count > 0] == offsets_t.diff()[count > 0]).all():
            return
        positions = offsets_t[:-1, None] + columns
        if not torch.equal(dense[prefix], support_t[positions[prefix]]):
            return
        if not torch.isneginf(logps[count == 0]).all():
            return
        lengths.append(count.numpy() if use_ray_zero_copy else count)
    data["rollout_topk_lengths"] = lengths
    del data["rollout_topk_token_ids"]


def _compute_rollout_mask_sums(rollout_ids: list[int], loss_masks: list[list[int]]) -> list[int]:
    """Whole-rollout loss-mask total per sample: every sibling of one rollout carries
    the sum over all of that rollout's samples, so the loss reducer reconstructs one
    token-weighted mean per rollout even when siblings land in different micro-batches."""
    totals: dict[int, int] = {}
    for rid, mask in zip(rollout_ids, loss_masks, strict=True):
        totals[rid] = totals.get(rid, 0) + sum(mask)
    return [totals[rid] for rid in rollout_ids]


def _reward_group_segments(args: Any, samples: list[Sample], prompt_group_sizes: list[int] | None) -> list[list[int]]:
    """Return the flattened row indices for each prompt reward group."""
    # Multi-LoRA records explicit prompt boundaries before flattening.
    if prompt_group_sizes is not None:
        assert sum(prompt_group_sizes) == len(
            samples
        ), f"prompt group sizes sum to {sum(prompt_group_sizes)}, but got {len(samples)} rewards"
        groups: list[list[int]] = []
        start = 0
        for size in prompt_group_sizes:
            end = start + size
            if size > 0:
                groups.append(list(range(start, end)))
            start = end
        return groups

    # Standard rollout samples carry their prompt identity in `group_index`.
    group_indices = [sample.group_index for sample in samples]
    if all(group_index is not None for group_index in group_indices):
        segments_by_group_index: dict[int, list[int]] = {}
        for segment_index, group_index in enumerate(group_indices):
            segments_by_group_index.setdefault(int(group_index), []).append(segment_index)
        return list(segments_by_group_index.values())

    # Legacy fixed-fanout batches store each prompt's segments contiguously.
    expected_samples = args.n_samples_per_prompt * args.rollout_batch_size
    if len(samples) == expected_samples:
        return [
            list(range(start, start + args.n_samples_per_prompt))
            for start in range(0, len(samples), args.n_samples_per_prompt)
        ]
    # Without prompt identities or a complete fixed layout, use one reward group.
    return [list(range(len(samples)))]


def _extract_gar_quality_factor(sample: Sample) -> float | None:
    meta = sample.metadata if isinstance(sample.metadata, dict) else None
    if not meta:
        return None
    factor = meta.get("gar_quality_factor")
    if factor is None and isinstance(meta.get("audit"), dict):
        factor = meta["audit"].get("gar_quality_factor")
    if isinstance(factor, (int, float)) and not isinstance(factor, bool):
        return float(factor)
    return None


def _normalize_rewards_by_rollout(
    args: Any,
    samples: list[Sample],
    raw_rewards: list[float],
    prompt_group_sizes: list[int] | None,
) -> list[float]:
    """Normalize one shared reward per rollout, then broadcast it to siblings."""
    if not samples:
        return []

    normalized_rewards = torch.empty(len(raw_rewards), dtype=torch.float)
    for prompt_segments in _reward_group_segments(args, samples, prompt_group_sizes):
        segments_by_rollout_key: dict[int | tuple[str, int], list[int]] = {}
        for segment_index in prompt_segments:
            sample = samples[segment_index]
            if sample.rollout_id is not None:
                rollout_key = sample.rollout_id
            elif sample.index is not None:
                rollout_key = sample.index
            else:
                rollout_key = ("row", segment_index)
            segments_by_rollout_key.setdefault(rollout_key, []).append(segment_index)

        rollout_segment_groups = list(segments_by_rollout_key.items())
        shared_rewards: list[float] = []
        for rollout_key, rollout_segments in rollout_segment_groups:
            sibling_rewards = [raw_rewards[segment_index] for segment_index in rollout_segments]
            if any(reward != sibling_rewards[0] for reward in sibling_rewards[1:]):
                raise ValueError(
                    f"all samples in rollout {rollout_key!r} must share one reward; "
                    f"rows {rollout_segments} have rewards {sibling_rewards}"
                )
            shared_rewards.append(sibling_rewards[0])

        rollout_rewards = torch.tensor(shared_rewards, dtype=torch.float)
        baseline = rollout_rewards.mean() if args.quantile_k is None else rollout_rewards.quantile(args.quantile_k)
        normalized_rollout_rewards = rollout_rewards - baseline
        if (
            args.advantage_estimator in ["grpo", "gspo", "cispo"]
            and args.grpo_std_normalization
            and len(rollout_rewards) > 1
        ):
            rollout_std = rollout_rewards.std()
            if rollout_std > 0:
                normalized_rollout_rewards = normalized_rollout_rewards / (rollout_std + 1e-6)

        if getattr(args, "use_gar_redistribution", False):
            quality_factors = [
                _extract_gar_quality_factor(samples[rollout_segments[0]])
                for _, rollout_segments in rollout_segment_groups
            ]
            normalized_rollout_rewards = redistribute_group_advantages_gar(
                normalized_rollout_rewards,
                quality_factors,
                factor_min=getattr(args, "gar_factor_min", 0.25),
                factor_max=getattr(args, "gar_factor_max", 2.0),
                max_scale_lambda=getattr(args, "gar_max_scale_lambda", None),
            )

        for (_, rollout_segments), normalized_reward in zip(
            rollout_segment_groups, normalized_rollout_rewards.tolist(), strict=True
        ):
            for segment_index in rollout_segments:
                normalized_rewards[segment_index] = normalized_reward

    return normalized_rewards.tolist()


def _post_process_rewards(
    args,
    samples: list[Sample] | list[list[Sample]],
    custom_reward_post_process_func,
    prompt_group_sizes: list[int] | None = None,
):
    if (f := custom_reward_post_process_func) is not None:
        return f(args, samples)

    raw_rewards = [sample.get_reward_value(args) for sample in samples]
    if (
        args.advantage_estimator in ["grpo", "gspo", "reinforce_plus_plus_baseline", "cispo"]
        and args.rewards_normalization
    ):
        normalized_rewards = _normalize_rewards_by_rollout(args, samples, raw_rewards, prompt_group_sizes)
        return raw_rewards, normalized_rewards

    return raw_rewards, raw_rewards


def split_train_data_by_dp(args, data: dict[str, Any], train_parallel_config: dict | None):
    """Split the train data across DP ranks and put the shards into the object store.

    When the training backend can consume a rollout-side schedule, the shards
    also carry the precomputed micro-batch layout; otherwise this falls back to
    the legacy split (the training side schedules locally)."""
    if can_schedule_on_rollout_side(args, data, train_parallel_config):
        shards = split_train_data_by_dp_scheduled_raw(args, data, train_parallel_config=train_parallel_config)
    else:
        shards = split_train_data_by_dp_raw(args, data, dp_size=train_parallel_config["dp_size"])
    store = object_store.get_instance()
    return [store.put(value=shard, value_spec=ROLLOUT_DATA_VALUE_SPEC) for shard in shards]


def can_schedule_on_rollout_side(args, data: dict[str, Any], train_parallel_config: dict | None) -> bool:
    """Whether the rollout side can precompute the full DP/mbs schedule."""
    if not has_full_schedule_config(train_parallel_config):
        return False
    if is_multi_lora_enabled(args):
        return False
    if "multimodal_train_inputs" in data:
        return False
    if "rollout_ids" not in data:
        return False
    global_batch_size = data.get("dynamic_global_batch_size", args.global_batch_size)
    return len(set(data["rollout_ids"])) >= global_batch_size


def split_train_data_by_dp_scheduled_raw(
    args, data: dict[str, Any], *, train_parallel_config: dict
) -> list[dict[str, Any]]:
    """DP split with the micro-batch schedule precomputed on the rollout side."""
    total_lengths = [len(t) for t in data["tokens"]]
    data["total_lengths"] = total_lengths

    global_batch_size = data.get("dynamic_global_batch_size", args.global_batch_size)
    partitions, micro_batch_indices, num_microbatches, num_rollouts = build_dp_schedule(
        args,
        train_parallel_config,
        total_lengths,
        global_batch_size=global_batch_size,
        rollout_indices=data["rollout_ids"],
    )
    logger.info(
        f"Rollout-side DP schedule: num_samples={len(total_lengths)}, "
        f"num_rollouts={num_rollouts}, num_microbatches={num_microbatches}"
    )

    shards = _package_shards(args, data, partitions)
    for rank, shard in enumerate(shards):
        shard["num_microbatches"] = num_microbatches
        shard["micro_batch_indices"] = micro_batch_indices[rank]
        shard["num_rollouts"] = num_rollouts
    return shards


def split_train_data_by_dp_raw(args, data: dict[str, Any], *, dp_size: int) -> list[dict[str, Any]]:
    """Split the train data by data parallel size."""
    total_lengths = [len(t) for t in data["tokens"]]
    data["total_lengths"] = total_lengths

    if args.balance_data:
        partitions = get_seqlen_balanced_partitions(total_lengths, dp_size, equal_size=True)
    else:
        partitions = [range(i, len(total_lengths), dp_size) for i in range(dp_size)]

    # Multi-LoRA: sort partitions by adapter slot so each microbatch is
    # contiguous-by-slot (required by the per-adapter token-count math).
    adapter_slots = data.get("adapter_slots")
    if adapter_slots is not None:
        partitions = [sorted(p, key=lambda i: adapter_slots[i]) for p in partitions]

    return _package_shards(args, data, partitions)


def _package_shards(args, data: dict[str, Any], partitions) -> list[dict[str, Any]]:
    """Package one rollout_data shard per DP rank from precomputed partitions."""
    shards = []

    for i in range(len(partitions)):
        rollout_data = {}
        partition = partitions[i]
        rollout_data["partition"] = partition
        for key in [
            "tokens",
            "multimodal_train_inputs",
            "response_lengths",
            "rewards",
            "truncated",
            "loss_masks",
            "round_number",
            "sample_indices",
            "rollout_ids",
            "rollout_mask_sums",
            "rollout_temperatures",
            "rollout_log_probs",
            "rollout_topk_token_ids",
            "rollout_topk_lengths",
            "rollout_topk_log_probs",
            "rollout_sampling_mask_ids",
            "rollout_sampling_mask_offsets",
            "rollout_routed_experts",
            "rollout_indexer_topk",
            "rollout_indexer_refs",
            "prompt",
            "teacher_log_probs",
            "turn_advantage_weights",
            "opd_reverse_kl",
            "seq_witness_ids",
            "weight_versions",
            "adapter_slots",
            "loss_weights",
            "advantages",
            "target_tokens",
        ]:
            if key not in data:
                continue
            val = [data[key][j] for j in partition]
            rollout_data[key] = val
        # keys that need to be splited at train side
        for key in [
            "raw_reward",
            "total_lengths",
            "dynamic_global_batch_size",
            "prompt_group_sizes",
            "loss_fn",
            "loss_fn_config",
        ]:
            if key not in data:
                continue
            rollout_data[key] = data[key]
        if "adapter_slots" in rollout_data:
            rollout_data["n_adapters"] = args.multi_lora_n_adapters
        shards.append(rollout_data)
    return shards


def process_rollout_data_shard(args, rollout_data):
    """Train-side completion of the DP split: drop the ``partition`` key and
    reorder the batch-global ``total_lengths`` into this shard's row order."""
    partition = rollout_data.pop("partition")
    total_lengths = rollout_data["total_lengths"]

    # save the seqlen of the whole rollout batch
    Timer().seq_lens = total_lengths
    rollout_data["total_lengths"] = [total_lengths[i] for i in partition]

    return rollout_data
