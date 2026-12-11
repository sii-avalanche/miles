import json
import logging
from collections import defaultdict
from pathlib import Path
from string import Formatter

import torch

from miles.utils.routed_experts import is_boxed_ray_ref, resolve_routed_experts
from miles.utils.types import Sample

logger = logging.getLogger(__name__)


def trajectory_rows(samples: list[Sample]) -> list[dict]:
    """One row per sample that recorded a raw conversation
    (``metadata["messages"]``, attached by the session / multi_turn paths).

    ``sample_occurrence`` counts over the FULL sample list -- the numbering the
    dashboard uses everywhere -- not over the recorded subset, so a sample
    stays addressable even when an earlier leaf of the same index recorded no
    conversation."""
    rows = []
    occurrences: defaultdict[int, int] = defaultdict(int)
    for sample in samples:
        occurrence = occurrences[sample.index]
        occurrences[sample.index] += 1
        messages = sample.metadata.get("messages") if sample.metadata else None
        if messages is None:
            continue
        rows.append(
            dict(
                sample_index=sample.index,
                sample_occurrence=occurrence,
                group_index=sample.group_index,
                status=sample.status.value,
                reward=sample.reward if isinstance(sample.reward, (int, float)) else None,
                prompt=sample.prompt,
                messages=messages,
            )
        )
    return rows


_warned_no_polars = False


def save_dashboard_columns(samples: list[Sample], path: Path) -> None:
    """Point-read mirror of the per-token rollout columns (parquet, one row
    per sample) so the dashboard token view never full-loads the .pt."""
    global _warned_no_polars
    try:
        import polars as pl
    except ImportError:
        if not _warned_no_polars:
            logger.warning("polars not installed; skipping dashboard_columns dump (pip install miles[dashboard])")
            _warned_no_polars = True
        return
    schema = dict(
        sample_index=pl.Int32,
        response_length=pl.Int32,
        total_length=pl.Int32,
        tokens=pl.List(pl.Int32),
        loss_mask=pl.List(pl.Int8),
        rollout_log_probs=pl.List(pl.Float32),
    )
    frame = pl.DataFrame(
        [
            dict(
                sample_index=sample.index,
                response_length=sample.response_length,
                total_length=len(sample.tokens),
                tokens=list(sample.tokens),
                loss_mask=sample.loss_mask,
                rollout_log_probs=sample.rollout_log_probs,
            )
            for sample in samples
        ],
        schema=schema,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp, row_group_size=8)
    tmp.replace(path)


def save_debug_trajectory_data(
    args, samples: list[Sample], rollout_id, evaluation: bool, trainer_model_id: str | None = None
):
    if (path_template := args.save_debug_trajectory_data) is None:
        return
    rows = trajectory_rows(samples)
    if not rows:
        return  # no conversations: no file (the dashboard keys off its presence)
    stem = _compute_dump_stem(rollout_id, evaluation=evaluation, trainer_model_id=trainer_model_id)
    path = _format_dump_path(path_template, stem=stem)
    logger.info(f"Save trajectory dump to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
    for sample in samples:
        if sample.metadata:
            sample.metadata.pop("messages", None)  # the sidecar is their home; keep the .pt lean


def load_debug_rollout_data(args, rollout_id: int) -> tuple[list[Sample], dict]:
    data, metadata = _load_rollout_data_file(Path(args.load_debug_rollout_data.format(rollout_id=rollout_id)))
    if (ratio := args.load_debug_rollout_data_subsample) is not None:
        original_num_rows = len(data)
        rough_subsample_num_rows = int(original_num_rows * ratio)
        data = data[: rough_subsample_num_rows // 2] + data[-rough_subsample_num_rows // 2 :]
        logger.info(
            f"Subsample loaded debug rollout data using {ratio=} and change num rows {original_num_rows} -> {len(data)}"
        )
    return data, metadata


def _sample_to_debug_dict(args, sample: Sample):
    data = sample.to_dict()
    routed_experts = data.get("rollout_routed_experts")
    if routed_experts is not None and (
        is_boxed_ray_ref(routed_experts)
        or isinstance(routed_experts, str)
        or (hasattr(routed_experts, "dtype") and str(routed_experts.dtype) != "int32")
    ):
        data["rollout_routed_experts"] = resolve_routed_experts(
            routed_experts,
            len(sample.tokens) - 1,
            args.num_layers,
            args.moe_router_topk,
        )
    return data


def _within_debug_dump_limit(args, rollout_id: int) -> bool:
    max_rollout_id = getattr(args, "save_debug_rollout_data_max_rollout_id", None)
    return max_rollout_id is None or rollout_id <= max_rollout_id


def save_debug_rollout_data(
    args, data, rollout_id, evaluation: bool, metadata: dict | None = None, trainer_model_id: str | None = None
) -> None:
    # TODO to be refactored (originally Buffer._set_data)
    if (path_template := args.save_debug_rollout_data) is not None:
        stem = _compute_dump_stem(rollout_id, evaluation=evaluation, trainer_model_id=trainer_model_id)
        path = _format_dump_path(path_template, stem=stem)

        samples = (
            [sample for info in data.values() for sample in _flatten_samples(info["samples"])]
            if evaluation
            else _flatten_samples(data)
        )
        save_debug_trajectory_data(args, samples, rollout_id, evaluation, trainer_model_id=trainer_model_id)
        save_dashboard_columns(samples, path.parent.parent / "dashboard_columns" / f"rollout_{stem}.parquet")

        if not _within_debug_dump_limit(args, rollout_id):
            logger.info(
                "Skip saving debug rollout .pt for rollout_id=%s (> save_debug_rollout_data_max_rollout_id=%s)",
                rollout_id,
                args.save_debug_rollout_data_max_rollout_id,
            )
            return

        logger.info(f"Save debug rollout data to {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        # TODO may improve the format
        dump_data = dict(samples=[_sample_to_debug_dict(args, sample) for sample in samples])
        torch.save(dict(rollout_id=rollout_id, metadata=metadata or {}, **dump_data), path)


def _flatten_samples(node) -> list[Sample]:
    out: list[Sample] = []

    def _walk(item):
        if isinstance(item, list):
            for sub in item:
                _walk(sub)
        else:
            out.append(item)

    _walk(node)
    return out


def save_debug_rollout_group(
    args,
    group: list[Sample],
    *,
    rollout_id: int,
    group_idx: int,
    trainer_model_id: str | None = None,
) -> Path | None:
    """Incrementally persist a single accepted (non-zero-variance) rollout group to disk.

    Writes atomically under ``<save_dir>/partial_groups/rollout_<stem>/group_<idx>_prompt<index>.pt``
    using the same sample schema as ``save_debug_rollout_data`` without mutating in-memory samples.
    """
    path_template = getattr(args, "save_debug_rollout_data", None)
    if path_template is None or not _within_debug_dump_limit(args, rollout_id):
        return None
    flat_group = _flatten_samples(group)
    stem = _compute_dump_stem(rollout_id, evaluation=False, trainer_model_id=trainer_model_id)
    base_path = _format_dump_path(path_template, stem=stem)
    out_dir = base_path.parent / "partial_groups" / f"rollout_{stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    first_idx = getattr(flat_group[0], "index", group_idx) if flat_group else group_idx
    path = out_dir / f"group_{group_idx:04d}_prompt{first_idx}.pt"
    tmp_path = out_dir / f".{path.name}.tmp"
    dump_data = dict(
        rollout_id=rollout_id,
        group_idx=group_idx,
        metadata={"partial_group": True, "group_idx": group_idx, "first_sample_index": first_idx},
        samples=[_sample_to_debug_dict(args, sample) for sample in flat_group],
    )
    torch.save(dump_data, tmp_path)
    tmp_path.replace(path)
    logger.info(f"Saved incremental debug rollout group {group_idx} ({len(flat_group)} samples) to {path}")
    return path


def load_debug_rollout_groups(
    args,
    *,
    rollout_id: int,
    max_groups: int | None = None,
    trainer_model_id: str | None = None,
) -> list[list[Sample]]:
    """Reload incrementally persisted non-zero-variance rollout groups for ``rollout_id``."""
    path_template = getattr(args, "save_debug_rollout_data", None)
    if path_template is None:
        return []
    stem = _compute_dump_stem(rollout_id, evaluation=False, trainer_model_id=trainer_model_id)
    base_path = _format_dump_path(path_template, stem=stem)
    out_dir = base_path.parent / "partial_groups" / f"rollout_{stem}"
    if not out_dir.is_dir():
        return []

    expected_n = getattr(args, "n_samples_per_prompt", None)
    groups: list[list[Sample]] = []
    for path in sorted(out_dir.glob("group_*.pt")):
        if max_groups is not None and len(groups) >= max_groups:
            break
        try:
            samples, _ = _load_rollout_data_file(path)
        except Exception as exc:
            logger.warning(f"Skipping unreadable partial rollout group {path}: {exc}")
            continue
        if expected_n is not None and len(samples) != expected_n:
            logger.warning(
                f"Skipping partial rollout group {path}: expected {expected_n} samples, got {len(samples)}"
            )
            continue
        groups.append(samples)

    if groups:
        logger.info(
            f"Resumed {len(groups)} incremental debug rollout groups for rollout_id={rollout_id} from {out_dir}"
        )
    return groups


def save_debug_rollout_prompt_progress(
    args,
    samples: list[Sample],
    *,
    prompt_key: int | str,
    target_size: int,
) -> Path | None:
    """Atomically save all completed samples of a prompt once non-zero reward variance appears.

    Called on the sample that first creates non-zero variance and on every subsequent
    completed sample of the same prompt (e.g. 2/8, 3/8, ..., 8/8), without waiting for
    the whole group to finish.
    """
    path_template = getattr(args, "save_debug_rollout_data", None)
    if path_template is None or not samples:
        return None
    max_rollout_id = getattr(args, "save_debug_rollout_data_max_rollout_id", None)
    if max_rollout_id is not None:
        if max_rollout_id < 0 or _format_dump_path(path_template, stem=str(max_rollout_id)).is_file():
            return None
    base_path = _format_dump_path(path_template, stem="0")
    out_dir = base_path.parent / "partial_groups" / "by_prompt"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"prompt_{prompt_key}.pt"
    tmp_path = out_dir / f".{path.name}.tmp"
    dump_data = dict(
        prompt_key=prompt_key,
        completed_count=len(samples),
        target_size=target_size,
        metadata={
            "partial_prompt": True,
            "prompt_key": prompt_key,
            "completed_count": len(samples),
            "target_size": target_size,
        },
        samples=[_sample_to_debug_dict(args, sample) for sample in samples],
    )
    torch.save(dump_data, tmp_path)
    tmp_path.replace(path)
    logger.info(
        f"Saved incremental nonzero-var prompt {prompt_key} ({len(samples)}/{target_size} samples) to {path}"
    )
    return path


def load_debug_rollout_prompt_progress(
    args,
    *,
    prompt_key: int | str,
    expected_prompt=None,
) -> list[Sample]:
    """Load previously saved non-aborted samples for ``prompt_key`` from ``partial_groups/by_prompt/``."""
    path_template = getattr(args, "save_debug_rollout_data", None)
    if path_template is None:
        return []
    base_path = _format_dump_path(path_template, stem="0")
    path = base_path.parent / "partial_groups" / "by_prompt" / f"prompt_{prompt_key}.pt"
    if not path.is_file():
        return []
    try:
        samples, _ = _load_rollout_data_file(path)
    except Exception as exc:
        logger.warning(f"Skipping unreadable partial prompt file {path}: {exc}")
        return []
    valid = [s for s in samples if getattr(s, "status", None) != Sample.Status.ABORTED]
    if not valid:
        return []
    if expected_prompt is not None and valid[0].prompt is not None and valid[0].prompt != expected_prompt:
        logger.warning(
            f"Skipping partial prompt file {path}: saved prompt does not match current prompt for prompt_key={prompt_key}"
        )
        return []
    logger.info(f"Resumed {len(valid)} saved samples for prompt_key={prompt_key} from {path}")
    return valid


def _format_dump_path(path_template: str, *, stem: str) -> Path:
    assert any(
        field_name == "rollout_id" for _, field_name, _, _ in Formatter().parse(path_template)
    ), f"Debug dump path template {path_template!r} must contain the {{rollout_id}} placeholder"
    return Path(path_template.format(rollout_id=stem))


def _compute_dump_stem(rollout_id, *, evaluation: bool, trainer_model_id: str | None) -> str:
    ans = str(rollout_id)
    if (x := trainer_model_id) is not None:
        ans = f"{x}_{ans}"
    if evaluation:
        ans = f"eval_{ans}"
    return ans


class RolloutDataInjectionUtil:
    @classmethod
    def should_inject(cls, args, rollout_id: int) -> bool:
        if args.ci_inject_rollout_data_path is None:
            return False
        return rollout_id >= args.ci_inject_rollout_data_start_rollout_id

    @classmethod
    def load(cls, args, rollout_id: int) -> tuple[list[Sample], dict]:
        path = Path(args.ci_inject_rollout_data_path.format(rollout_id=rollout_id))
        assert path.is_file(), f"Recorded rollout data to inject is missing: {path}"
        logger.info(f"CI rollout-data injection: replacing generated data of rollout {rollout_id} with {path}")
        return _load_rollout_data_file(path)

    @classmethod
    def assert_matches_generated(
        cls, args, *, generated: list[Sample], injected: list[Sample], rollout_id: int
    ) -> None:
        min_match_ratio: float = args.ci_inject_rollout_data_min_match_ratio
        assert len(generated) == len(
            injected
        ), f"rollout {rollout_id}: sample count mismatch, generated {len(generated)} vs injected {len(injected)}"

        ratios: list[float] = []
        for index, (generated_sample, injected_sample) in enumerate(zip(generated, injected, strict=True)):
            assert cls._prompt_tokens(generated_sample) == cls._prompt_tokens(injected_sample), (
                f"rollout {rollout_id}: prompt tokens mismatch at sample {index}; "
                "injected recording does not pair with the generated batch"
            )
            ratios.append(cls._response_token_match_ratio(generated_sample, injected_sample))

        mean_ratio = sum(ratios) / len(ratios)
        logger.info(
            f"CI rollout-data injection match for rollout {rollout_id}: "
            f"mean response token match {mean_ratio:.4f} (min {min(ratios):.4f}, "
            f"threshold {min_match_ratio}) over {len(ratios)} samples"
        )
        assert mean_ratio > min_match_ratio, (
            f"rollout {rollout_id}: generated responses match the injected recording at only "
            f"{mean_ratio:.4f} (threshold {min_match_ratio}); the engine "
            "weights likely diverged from the baseline beyond ulp-level drift"
        )

    @classmethod
    def _response_token_match_ratio(cls, a: Sample, b: Sample) -> float:
        response_a = cls._response_tokens(a)
        response_b = cls._response_tokens(b)
        denominator = max(len(response_a), len(response_b))
        if denominator == 0:
            return 1.0
        matched = sum(token_a == token_b for token_a, token_b in zip(response_a, response_b, strict=False))
        return matched / denominator

    @classmethod
    def _prompt_tokens(cls, sample: Sample) -> list[int]:
        return sample.tokens[: len(sample.tokens) - sample.response_length]

    @classmethod
    def _response_tokens(cls, sample: Sample) -> list[int]:
        return sample.tokens[len(sample.tokens) - sample.response_length :]


def _load_rollout_data_file(path: Path) -> tuple[list[Sample], dict]:
    payload = torch.load(path, weights_only=False)
    data = [Sample.from_dict(sample) for sample in payload["samples"]]
    metadata = payload.get("metadata") or {}
    return data, metadata
