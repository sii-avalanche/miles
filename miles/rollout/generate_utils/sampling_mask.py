from argparse import Namespace
from collections.abc import Mapping, Sequence

import numpy as np
import torch

from miles.utils.sampling_mask import RolloutSamplingMask
from miles.utils.types import Sample


def should_return_sampling_mask(
    args: Namespace,
    sampling_params: Mapping[str, object] | None = None,
    *,
    evaluation: bool = False,
) -> bool:
    """Validate whether a training request must return its realized sampling support."""
    if evaluation:
        return False

    params = sampling_params or {}
    return validate_sampling_support_request(
        params,
        replay_enabled=args.use_sampling_support_replay,
        expected_temperature=float(getattr(args, "rollout_temperature", 1.0)),
    )


def validate_sampling_support_request(
    sampling_params: Mapping[str, object],
    *,
    replay_enabled: bool,
    expected_temperature: float | None,
) -> bool:
    """Validate one resolved training request against its sampling replay contract."""
    request_top_p = float(1.0 if sampling_params.get("top_p") is None else sampling_params["top_p"])
    if not 0.0 < request_top_p <= 1.0:
        raise ValueError(f"training request top_p must be in (0, 1], got {request_top_p}")

    if not replay_enabled:
        raw_top_k = sampling_params.get("top_k")
        request_top_k = -1 if raw_top_k is None else int(raw_top_k)
        if request_top_p < 1.0 or request_top_k > 0:
            raise ValueError("bounded training-request sampling requires bounded rollout sampling")
        return False

    missing_params = [name for name in ("top_p", "top_k", "temperature") if sampling_params.get(name) is None]
    if missing_params:
        raise ValueError(f"sampling-support replay requires explicit request parameters: {', '.join(missing_params)}")

    request_top_k = int(sampling_params["top_k"])
    if request_top_k <= 0:
        raise ValueError(f"training request top_k must be positive, got {request_top_k}")

    request_temperature = float(sampling_params["temperature"])
    if expected_temperature is None:
        raise ValueError("sampling-support replay requires a registered training temperature")
    if request_temperature != expected_temperature:
        raise ValueError(
            f"request temperature {request_temperature} does not match the training temperature "
            f"{expected_temperature}"
        )

    unsupported = {
        "frequency_penalty": (0, 0.0, None),
        "presence_penalty": (0, 0.0, None),
        "repetition_penalty": (1, 1.0, None),
        "logit_bias": ({}, None),
        "custom_logit_processor": (None,),
    }
    for name, allowed_values in unsupported.items():
        if sampling_params.get(name) not in allowed_values:
            raise ValueError(
                f"{name} is not supported with sampling-support replay because "
                "the trainer cannot reproduce its logit transformation"
            )
    return True


def _sampling_mask_from_supports(
    token_ids: Sequence[int],
    supports: Sequence[Sequence[int]],
) -> RolloutSamplingMask:
    if len(token_ids) != len(supports):
        raise ValueError(f"sampling support length {len(supports)} != token length {len(token_ids)}")

    for token_id, support in zip(token_ids, supports, strict=True):
        if not support:
            raise ValueError("sampling support must contain at least one token")
        if int(token_id) not in support:
            raise ValueError(f"sampled token {token_id} is absent from its sampling support")
    return RolloutSamplingMask.from_mask_list(supports)


def _decode_binary_sampling_metadata(
    output_token_ids: Sequence[int],
    supports: Mapping,
    log_probs: Mapping,
    sampling_logprobs_mode: str,
) -> tuple[RolloutSamplingMask, list[float]]:
    if sampling_logprobs_mode not in ("support", "selected"):
        raise ValueError(f"Unsupported sampling logprobs mode: {sampling_logprobs_mode}")
    n = len(output_token_ids)
    if (
        supports.get("version") != 1
        or log_probs.get("version") != 1
        or supports.get("num_rows") != n
        or log_probs.get("num_rows") != n
        or log_probs.get("mode") != sampling_logprobs_mode
    ):
        raise ValueError("Unsupported binary sampling mask/logprobs version, mode, or row count")

    lengths_raw = supports.get("lengths_i32_le")
    ids_raw = supports.get("ids_i32_le")
    logps_raw = log_probs.get("logps_f32_le")
    if not (isinstance(lengths_raw, bytes) and isinstance(ids_raw, bytes) and isinstance(logps_raw, bytes)):
        raise ValueError("Binary sampling mask/logprobs arrays must be bytes")
    if len(lengths_raw) != n * 4:
        raise ValueError("Binary sampling mask lengths byte size mismatch")

    lengths = np.frombuffer(lengths_raw, dtype="<i4")
    if n == 0:
        if len(ids_raw) != 0 or len(logps_raw) != 0:
            raise ValueError("Binary sampling mask/logprobs must be empty when num_rows == 0")
        return RolloutSamplingMask.from_mask_list([]), []

    if np.any(lengths <= 0):
        raise ValueError("sampling support must contain at least one token")
    total_ids = int(lengths.sum(dtype=np.int64))
    if len(ids_raw) != total_ids * 4:
        raise ValueError("Binary sampling mask ids byte size mismatch")
    expected_logps = total_ids if sampling_logprobs_mode == "support" else n
    if len(logps_raw) != expected_logps * 4:
        raise ValueError("Binary sampling logprobs byte size mismatch")

    flat_ids = np.frombuffer(ids_raw, dtype="<i4")
    flat_logps = np.frombuffer(logps_raw, dtype="<f4")
    if np.any(flat_ids < 0) or np.isnan(flat_logps).any() or np.isposinf(flat_logps).any():
        raise ValueError("Invalid binary sampling mask/logprobs values")

    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])

    row_indices = np.repeat(np.arange(n, dtype=np.int64), lengths)
    target_ids = np.asarray(output_token_ids, dtype=np.int64)
    matches = flat_ids.astype(np.int64) == target_ids[row_indices]
    match_counts = np.bincount(row_indices[matches], minlength=n)
    missing = np.flatnonzero(match_counts == 0)
    if missing.size:
        raise ValueError(f"sampled token {output_token_ids[int(missing[0])]} is absent from its sampling support")

    if sampling_logprobs_mode == "support":
        if np.any(match_counts != 1):
            raise ValueError("Sampled token must occur exactly once in its sampling support")
        selected = flat_logps[matches].astype(float).tolist()
    else:
        selected = flat_logps.astype(float).tolist()

    sampling_mask = RolloutSamplingMask(
        ids=torch.from_numpy(flat_ids.astype(np.int32, copy=True)),
        offsets=torch.from_numpy(offsets),
    )
    return sampling_mask, selected


def decode_sampling_metadata_chunk(
    output_token_ids: Sequence[int],
    meta_info: dict,
    *,
    aborted: bool = False,
    sampling_logprobs_mode: str = "selected",
) -> tuple[RolloutSamplingMask, list[float]]:
    """Decode one segment's realized support mask and sampled-token log-probs without mutating Sample."""
    supports = meta_info.get("output_token_sampling_mask")
    log_probs = meta_info.get("output_token_sampling_logprobs")
    if supports is None or log_probs is None:
        finish_reason = meta_info.get("finish_reason") or {}
        if (aborted or finish_reason.get("type") == "abort") and not output_token_ids:
            return RolloutSamplingMask.from_mask_list([]), []
        raise ValueError(
            "SGLang response is missing output_token_sampling_mask or "
            "output_token_sampling_logprobs; use an SGLang build with the "
            "native return_sampling_mask primitive"
        )
    if isinstance(supports, Mapping) and isinstance(log_probs, Mapping):
        return _decode_binary_sampling_metadata(
            output_token_ids, supports, log_probs, sampling_logprobs_mode
        )
    if isinstance(supports, Mapping) or isinstance(log_probs, Mapping):
        raise ValueError("output_token_sampling_mask and output_token_sampling_logprobs must use matching formats")
    if len(log_probs) != len(output_token_ids):
        raise ValueError(f"sampling log-prob length {len(log_probs)} != output token length {len(output_token_ids)}")

    sampling_mask = _sampling_mask_from_supports(output_token_ids, supports)
    if sampling_logprobs_mode == "support":
        selected = []
        for token_id, support, row in zip(output_token_ids, supports, log_probs, strict=True):
            if not isinstance(row, (list, tuple)) or len(row) != len(support):
                raise ValueError("SGLang support log-probs must align with the sampling support IDs")
            matches = [i for i, candidate in enumerate(support) if candidate == token_id]
            if len(matches) != 1:
                raise ValueError("Sampled token must occur exactly once in its sampling support")
            selected.append(float(row[matches[0]]))
    elif sampling_logprobs_mode == "selected":
        if any(isinstance(row, (list, tuple)) for row in log_probs):
            raise ValueError("SGLang selected sampling log-probs must be scalar")
        selected = [float(value) for value in log_probs]
    else:
        raise ValueError(f"Unsupported sampling logprobs mode: {sampling_logprobs_mode}")
    return sampling_mask, selected


def append_sampling_metadata(
    sample: Sample,
    output_token_ids: Sequence[int],
    meta_info: dict,
    *,
    aborted: bool = False,
    sampling_logprobs_mode: str = "selected",
) -> list[float]:
    """Append SGLang's realized support and return sampled-token log-probs."""
    sampling_mask, selected = decode_sampling_metadata_chunk(
        output_token_ids,
        meta_info,
        aborted=aborted,
        sampling_logprobs_mode=sampling_logprobs_mode,
    )
    _append_sampling_mask(sample, sampling_mask)
    return selected


def forced_sampling_mask(token_ids: Sequence[int]) -> RolloutSamplingMask:
    """Build singleton support CSR directly without allocating one Python list per forced token."""
    n = len(token_ids)
    if n == 0:
        return RolloutSamplingMask(
            ids=torch.empty(0, dtype=torch.int32),
            offsets=torch.zeros(1, dtype=torch.long),
        )
    ids = torch.as_tensor(np.asarray(token_ids, dtype=np.int32), dtype=torch.int32)
    offsets = torch.arange(n + 1, dtype=torch.long)
    return RolloutSamplingMask(ids=ids, offsets=offsets)


def append_forced_sampling_tokens(sample: Sample, token_ids: Sequence[int]) -> None:
    """Record singleton support for non-sampled tokens inserted by the environment."""
    _append_sampling_mask(sample, forced_sampling_mask(token_ids))


def merge_sampling_masks(
    first: Sample,
    observation_token_ids: Sequence[int],
    second: Sample,
) -> RolloutSamplingMask | None:
    """Merge two per-response ragged masks with forced observation tokens between them."""
    first_mask = first.rollout_sampling_mask
    second_mask = second.rollout_sampling_mask
    if first_mask is None or second_mask is None:
        if first_mask is None and second_mask is None:
            return None
        raise ValueError("cannot merge samples unless both turns carry a complete rollout sampling mask")

    observation_mask = forced_sampling_mask(observation_token_ids)
    return RolloutSamplingMask.concatenate((first_mask, observation_mask, second_mask))


def _append_sampling_mask(sample: Sample, sampling_mask: RolloutSamplingMask) -> None:
    if sample.rollout_sampling_mask is None:
        if sample.response_length != 0:
            raise ValueError("cannot initialize a sampling mask after response tokens have already been appended")
        sample.rollout_sampling_mask = sampling_mask
        return

    if len(sample.rollout_sampling_mask) != sample.response_length:
        raise ValueError(
            f"sampling mask length {len(sample.rollout_sampling_mask)} is not aligned with "
            f"response_length {sample.response_length} before appending"
        )
    sample.rollout_sampling_mask = RolloutSamplingMask.concatenate((sample.rollout_sampling_mask, sampling_mask))
