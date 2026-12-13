"""Data buffer between fully-async rollout production and training consumption.

``DataBuffer`` is the contract (put / get / get_metrics); ``DefaultDataBuffer``
is the built-in implementation, replaceable via ``--custom-async-data-buffer-path``.
Every group-level decision lives here — what to keep, what to hand to
``--async-unused-samples-handler`` — so a custom buffer owns all of it. Only
``--rollout-sample-filter-path`` stays outside: it runs on the assembled batch.
"""

import asyncio
import json
import logging
import os
import random
import time
import uuid
from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from miles.backends.megatron_utils.megatron_config import resolve_megatron_config
from miles.dashboard import hooks as dashboard_hooks
from miles.rollout.filter_hub.base_types import MetricGatherer, call_dynamic_filter, iter_samples
from miles.rollout.filter_hub.common_filters import (
    GroupWeightVersionStats,
    apply_aborted_filter,
    apply_missing_reward_filter,
    group_staleness,
    group_weight_version_stats,
)
from miles.utils.function_registry import load_function
from miles.rollout.sample_mixer import Outcome, SampleMixer
from miles.utils.sample_replay_spool import cleanup_samples_replay_spool
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

# A finished group is list[Sample], or list[list[Sample]] when a generate function
# returns multiple samples per trajectory (e.g. multi-agent).
Group = list[Sample | list[Sample]]

DATA_BUFFER_PATH_PER_MODEL_FLAG = "--custom-async-data-buffer-path-per-model"


def add_data_buffer_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        DATA_BUFFER_PATH_PER_MODEL_FLAG,
        type=str,
        nargs="+",
        default=None,
        metavar="MODEL_ID=PATH",
        help=(
            "Per policy form of --custom-async-data-buffer-path, e.g. "
            "--custom-async-data-buffer-path-per-model solver=pkg.SolverBuffer. A run training several "
            "policies composes one buffer per policy (see DefaultMultiDataBuffer); each model id named "
            "here gets that class instead of the built-in one, and every model id left out keeps it. "
            "The model ids are the --megatron-config ones."
        ),
    )


# =================================== shared ===================================


def resolve_rollout_monitor_dir(args: Namespace, recording: Mapping[str, Any] | None = None) -> Path | None:
    """Locate a lightweight monitor sidecar dir (zero tensor dumps) from explicit config/env."""
    try:
        raw_dir = (
            getattr(args, "rollout_monitor_dir", None)
            or os.environ.get("MILES_MONITOR_DIR")
            or os.environ.get("AVATRAIN_MONITOR_DIR")
        )
        if raw_dir:
            target = Path(raw_dir)
        elif run_dir := os.environ.get("RUN_DIR"):
            rp = Path(run_dir)
            if not (rp.is_dir() and os.access(rp, os.W_OK)):
                return None
            target = rp / ".rl_monitor"
        else:
            return None
        rec = (
            recording
            if recording is not None
            else ((getattr(args, "avacore_config", None) or {}).get("record") or {})
        )
        if rec_run := rec.get("run"):
            target = target / str(rec_run)
        target.mkdir(parents=True, exist_ok=True)
        return target
    except Exception:
        return None


_resolve_lightweight_monitor_dir = resolve_rollout_monitor_dir


def first_sample(group: Group) -> Sample:
    return group[0][0] if isinstance(group[0], list) else group[0]


@dataclass(frozen=True)
# ================================== contract ==================================


class DataBufferConstructorInput:
    args: Namespace
    unused_handler_fn: Callable[[list[Sample]], None]  # --async-unused-samples-handler, applied to unused groups
    trainer_model_id: str | None = None
    sample_mixer: SampleMixer | None = None


@dataclass
class DataBufferInput:
    prompt_group: list[Sample]  # resubmittable, for recycling
    group: Group  # finished samples
    domain: str | None = None
    dispatch_time: float | None = None


class DataBuffer(ABC):
    """Store for finished groups between rollout production and training consumption.

    The producer puts each finished group as it completes; the consumer gets one
    group at a time; get_metrics is collected once per training step. Storage,
    ordering, and filtering are invisible to callers — an implementation is free
    to reject a group on put, on get, or not at all.
    """

    @abstractmethod
    async def put(self, input: DataBufferInput) -> None:
        """Accept a finished group; may store it, reject it, or evict to make room."""

    @abstractmethod
    async def get(self, **context) -> DataBufferInput:
        """Return one group to train on, waiting until one is available.

        ``context`` is the extra information for sample processing at get() time,
        including the ``trainer_model_id`` whose groups are asked for.
        """

    @abstractmethod
    def get_metrics(self, trainer_model_id: str | None = None) -> dict[str, float]:
        """Report the metrics of one policy since its previous call (its window counters reset here)."""

    def report_pool(self, event: str, *, trainer_model_id: str | None = None, **details) -> None:
        """Optional dashboard event; does not change filtering."""


# ============================= one policy buffer ==============================


class DefaultDataBuffer(DataBuffer):
    """FIFO buffer of finished groups, filtering out what training should not see.

    Rejected on put, because the verdict is fixed once the group is generated:

    - aborted groups (the generate function gave up, e.g. an agentic collect timeout)
    - groups with a missing reward
    - groups ``--dynamic-sampling-filter-path`` does not keep

    Rejected on get, because staleness depends on when the group is consumed:

    - groups beyond ``--max-weight-staleness``

    Dataflow control options:

    (1) capacity: ``--async-data-buffer-capacity-factor`` bounds the buffer at
        floor(factor * rollout_batch_size) groups; when full, put blocks until
        training consumes.
    (2) unused handling: ``--async-unused-samples-handler`` decides what happens
        to aborted and stale groups: drop discards them, retry recycles their
        prompts for regeneration. Missing-reward and custom-filter rejections
        are discarded directly.
    """

    def __init__(self, input: DataBufferConstructorInput):
        args = input.args
        self._args = args

        self._buffer: list[DataBufferInput] = []
        assert args.async_data_buffer_capacity_factor > 0
        self._capacity = int(args.async_data_buffer_capacity_factor * args.rollout_batch_size)
        assert self._capacity >= 1
        self._sampling_mode = getattr(args, "async_data_buffer_sampling_mode", "fifo")
        if self._sampling_mode not in ("fifo", "random"):
            raise ValueError(f"Unsupported async_data_buffer_sampling_mode: {self._sampling_mode!r}")
        self._rng = random.Random(getattr(args, "seed", None))

        self._unused_handler_fn = input.unused_handler_fn
        self._sample_mixer = input.sample_mixer
        self._dynamic_filter = load_function(args.dynamic_sampling_filter_path)
        self._cond = asyncio.Condition()
        self._current_version: int | None = None
        self._dashboard_enabled = getattr(args, "use_miles_dashboard", False)
        self._trainer_model_id = input.trainer_model_id
        self._published_version: int | None = None
        self._queued_versions: list[tuple[int | None, int]] = []
        self._version_counts = Counter()
        self._batch_version_counts = Counter()
        self._mixed_groups = 0
        self._batch_progress = {}
        self._monitor_dir = _resolve_lightweight_monitor_dir(args)

        self._metric_gatherer = MetricGatherer()
        self._metric_aborted_groups = 0
        self._metric_stale_groups = 0
        self._metric_consumed_staleness: list[int] = []
        self._metric_selected_newest_lag: list[int] = []
        self._metric_selected_version_span: list[int] = []
        self._metric_selected_token_lag_sum = 0.0
        self._metric_selected_versioned_tokens = 0
        self._metric_selected_samples = 0
        self._metric_selected_versioned_samples = 0

        cache_dir = getattr(args, "async_data_buffer_cache_dir", None)
        self._cache_dir: Path | None = None
        self._entry_cache_paths: list[Path | None] = []
        if cache_dir:
            base = Path(cache_dir)
            self._cache_dir = base / self._trainer_model_id if self._trainer_model_id else base
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._load_cached_groups()

    def _load_cached_groups(self) -> None:
        if self._cache_dir is None:
            return
        loaded = 0
        for path in sorted(self._cache_dir.glob("group_*.pt")):
            if len(self._buffer) >= self._capacity:
                break
            try:
                entry = torch.load(path, weights_only=False)
                if not isinstance(entry, DataBufferInput):
                    logger.warning("Skipping invalid async buffer cache file %s (unexpected type %s)", path, type(entry))
                    continue
            except Exception as exc:
                logger.warning("Failed to load async buffer cache file %s: %s", path, exc)
                continue
            if self._sample_mixer is not None:
                restored_domain = self._entry_domain(entry)
                if restored_domain is not None:
                    self._sample_mixer.on_restore_buffered(restored_domain)
            self._buffer.append(entry)
            self._entry_cache_paths.append(path)
            stats = group_weight_version_stats(entry.group)
            mixed = int(stats.oldest_version != stats.newest_version)
            self._queued_versions.append((stats.oldest_version, mixed))
            self._version_counts[stats.oldest_version] += 1
            self._mixed_groups += mixed
            loaded += 1
        if loaded:
            logger.info("Restored %d cached finished groups from %s", loaded, self._cache_dir)
            self.report_pool("restore")

    @staticmethod
    def _materialize_entry_for_disk(entry: DataBufferInput) -> DataBufferInput:
        """Convert Samples through to_dict()/from_dict() so transient SampleReplaySpool
        handles are materialized (preserving R3, SC top-k, and RolloutSamplingMask)
        before saving group_*.pt to disk."""

        def _clone_sample(s: Sample) -> Sample:
            return Sample.from_dict(s.to_dict())

        materialized_group: Group = [
            [_clone_sample(sub) for sub in item] if isinstance(item, list) else _clone_sample(item)
            for item in entry.group
        ]
        materialized_prompts = [_clone_sample(s) for s in entry.prompt_group]
        return DataBufferInput(
            prompt_group=materialized_prompts,
            group=materialized_group,
            domain=entry.domain,
            dispatch_time=entry.dispatch_time,
        )

    def _persist_group(self, entry: DataBufferInput) -> Path | None:
        if self._cache_dir is None:
            return None
        name = f"group_{time.time_ns()}_{uuid.uuid4().hex[:8]}.pt"
        target = self._cache_dir / name
        tmp = self._cache_dir / f".{name}.tmp"
        try:
            disk_entry = self._materialize_entry_for_disk(entry)
            torch.save(disk_entry, tmp)
            os.replace(tmp, target)
            return target
        except Exception as exc:
            logger.warning("Failed to persist async buffer group to %s: %s", target, exc)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return None

    @staticmethod
    def _remove_cached_group(path: Path | None) -> None:
        if path is None:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to remove consumed async buffer cache file %s: %s", path, exc)

    def report_pool(self, event: str, *, trainer_model_id: str | None = None, **details) -> None:
        if event == "batch_start":
            self._batch_version_counts.clear()
        for key in ("batch_groups", "batch_target_groups"):
            if key in details:
                self._batch_progress[key] = details.pop(key)
        if event == "weight_published":
            self._published_version = details.pop("current_version")
        versions_dict = {str(k) if k is not None else "unknown": v for k, v in self._version_counts.items() if v}
        batch_versions_dict = {
            str(k) if k is not None else "unknown": v for k, v in self._batch_version_counts.items() if v
        }
        if self._dashboard_enabled:
            dashboard_hooks.report_data_buffer(
                len(self._buffer),
                capacity=self._capacity,
                current_version=self._published_version,
                versions=versions_dict,
                mixed_groups=self._mixed_groups,
                trainer_model_id=self._trainer_model_id,
                event=event,
                **self._batch_progress,
                **details,
            )
        if self._monitor_dir is not None:
            try:
                rec = {
                    "ts": time.time(),
                    "event": event,
                    "length": len(self._buffer),
                    "capacity": self._capacity,
                    "current_version": self._published_version,
                    "versions": versions_dict,
                    "batch_versions": batch_versions_dict,
                    "mixed_groups": self._mixed_groups,
                    "trainer_model_id": self._trainer_model_id,
                    **self._batch_progress,
                    **details,
                }
                if self._sample_mixer is not None:
                    rec["sample_mixer"] = self._sample_mixer.snapshot()
                with (self._monitor_dir / "data_buffer.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception:
                pass
        if event == "batch_ready":
            self._batch_version_counts.clear()

    def _entry_domain(self, entry: DataBufferInput) -> str | None:
        if entry.domain is not None:
            return entry.domain
        if self._sample_mixer is not None and entry.prompt_group:
            return self._sample_mixer.domain_of(entry.prompt_group[0])
        return None

    async def put(self, input: DataBufferInput) -> None:
        outcome = self._preput_filter_outcome(input)
        domain: str | None = None
        if self._sample_mixer is not None:
            domain = self._entry_domain(input)
            assert domain is not None
            latency_s = (time.monotonic() - input.dispatch_time) if input.dispatch_time is not None else None
            self._sample_mixer.on_complete(domain, outcome=outcome, latency_s=latency_s)
        if outcome != "accepted":
            cleanup_samples_replay_spool(input.group)
            return

        cache_path = await asyncio.to_thread(self._persist_group, input) if self._cache_dir is not None else None
        try:
            async with self._cond:
                while len(self._buffer) >= self._capacity:
                    await self._cond.wait()
                self._buffer.append(input)
                self._entry_cache_paths.append(cache_path)
                stats = group_weight_version_stats(input.group)
                mixed = int(stats.oldest_version != stats.newest_version)
                self._queued_versions.append((stats.oldest_version, mixed))
                self._version_counts[stats.oldest_version] += 1
                self._mixed_groups += mixed
                self.report_pool("put")
                self._cond.notify_all()
        except BaseException:
            if self._sample_mixer is not None and domain is not None:
                self._sample_mixer.on_put_cancelled(domain)
            self._remove_cached_group(cache_path)
            raise

    def _preput_filter(self, input: DataBufferInput) -> bool:
        return self._preput_filter_outcome(input) == "accepted"

    def _preput_filter_outcome(self, input: DataBufferInput) -> Outcome:
        output = apply_aborted_filter(self._args, input.group)
        if not output.keep:
            self._metric_aborted_groups += 1
            self.report_pool("reject", reason="aborted")
            self._unused_handler_fn(input.prompt_group)
            return "aborted"

        output = apply_missing_reward_filter(self._args, input.group)
        if not output.keep:
            self._metric_gatherer.on_dynamic_filter_drop(reason=output.reason)
            self.report_pool("reject", reason=output.reason)
            return "filtered"

        self._metric_gatherer.on_group_before_dynamic_filter(self._args, input.group)
        output = call_dynamic_filter(self._dynamic_filter, self._args, input.group)
        if not output.keep:
            self._metric_gatherer.on_dynamic_filter_drop(reason=output.reason)
            self.report_pool("reject", reason=output.reason)
            return "filtered"
        return "accepted"

    async def get(self, current_version: int | None = None, **_) -> DataBufferInput:
        if current_version is not None:
            self._current_version = current_version
        async with self._cond:
            while True:
                while not self._buffer:
                    await self._cond.wait()
                if self._sample_mixer is not None:
                    # SampleMixer overrides fifo/random dequeue order to pick the oldest entry from the most
                    # underrepresented available domain, keeping both domain ratios balanced and staleness low.
                    domains = [self._entry_domain(e) for e in self._buffer]
                    idx = self._sample_mixer.select_buffered_index(domains)  # type: ignore[arg-type]
                else:
                    idx = 0 if self._sampling_mode == "fifo" else self._rng.randrange(len(self._buffer))
                entry = self._buffer.pop(idx)
                cache_path = self._entry_cache_paths.pop(idx)
                self._remove_cached_group(cache_path)
                if idx < len(self._queued_versions):
                    version, mixed = self._queued_versions.pop(idx)
                    self._version_counts[version] -= 1
                    if self._version_counts[version] <= 0:
                        self._version_counts.pop(version, None)
                    self._mixed_groups = max(0, self._mixed_groups - mixed)
                else:
                    version = None
                self._cond.notify_all()  # wake producers blocked on a full buffer

                entry_domain = self._entry_domain(entry) if self._sample_mixer is not None else None
                version_stats = group_weight_version_stats(entry.group)
                staleness = version_stats.oldest_lag(current_version)
                if staleness is not None:
                    if self._args.max_weight_staleness is not None and staleness > self._args.max_weight_staleness:
                        logger.info(f"Filtered stale group ({staleness=} > max={self._args.max_weight_staleness})")
                        self._metric_stale_groups += 1
                        self.report_pool("reject", reason="stale")
                        cleanup_samples_replay_spool(entry.group)
                        if self._sample_mixer is not None and entry_domain is not None:
                            self._sample_mixer.on_stale(entry_domain)
                        self._unused_handler_fn(entry.prompt_group)
                        continue
                    self._metric_consumed_staleness.append(staleness)
                if self._sample_mixer is not None and entry_domain is not None:
                    self._sample_mixer.on_consume(entry_domain)
                self._batch_version_counts[version if version is not None else version_stats.oldest_version] += 1
                self.report_pool("get")
                self._record_selected_version_stats(version_stats, current_version)
                return entry

    def _record_selected_version_stats(
        self,
        stats: GroupWeightVersionStats,
        current_version: int | None,
    ) -> None:
        self._metric_selected_samples += stats.sample_count
        self._metric_selected_versioned_samples += stats.versioned_sample_count

        if stats.oldest_version is not None and stats.newest_version is not None:
            self._metric_selected_version_span.append(stats.newest_version - stats.oldest_version)

        newest_lag = stats.newest_lag(current_version)
        if newest_lag is not None:
            self._metric_selected_newest_lag.append(newest_lag)

        token_weighted_lag = stats.token_weighted_lag(current_version)
        if token_weighted_lag is not None:
            self._metric_selected_token_lag_sum += token_weighted_lag * stats.versioned_token_count
            self._metric_selected_versioned_tokens += stats.versioned_token_count

    def get_metrics(self, trainer_model_id: str | None = None) -> dict[str, float]:
        prefix = "rollout/fully_async/"
        metrics = {
            f"{prefix}queue_size": len(self._buffer),
            f"{prefix}aborted_groups_filtered": self._metric_aborted_groups,
            f"{prefix}stale_groups_filtered": self._metric_stale_groups,
            **self._metric_gatherer.collect(),
        }
        if consumed := self._metric_consumed_staleness:
            metrics[f"{prefix}avg_staleness"] = sum(consumed) / len(consumed)
            metrics[f"{prefix}max_staleness"] = max(consumed)
        if newest_lag := self._metric_selected_newest_lag:
            metrics[f"{prefix}avg_post_generation_staleness"] = sum(newest_lag) / len(newest_lag)
            metrics[f"{prefix}max_post_generation_staleness"] = max(newest_lag)
        if version_span := self._metric_selected_version_span:
            metrics[f"{prefix}avg_generation_version_span"] = sum(version_span) / len(version_span)
            metrics[f"{prefix}max_generation_version_span"] = max(version_span)
        if self._metric_selected_versioned_tokens:
            metrics[f"{prefix}token_weighted_staleness"] = (
                self._metric_selected_token_lag_sum / self._metric_selected_versioned_tokens
            )
        if self._metric_selected_samples:
            metrics[f"{prefix}weight_version_sample_coverage"] = (
                self._metric_selected_versioned_samples / self._metric_selected_samples
            )
        buffered = [
            s for entry in self._buffer if (s := group_staleness(entry.group, self._current_version)) is not None
        ]
        if buffered:
            metrics[f"{prefix}buffer_avg_staleness"] = sum(buffered) / len(buffered)
            metrics[f"{prefix}buffer_max_staleness"] = max(buffered)
        if self._sample_mixer is not None:
            metrics.update(self._sample_mixer.get_metrics())

        self._metric_gatherer = MetricGatherer()
        self._metric_consumed_staleness = []
        self._metric_selected_newest_lag = []
        self._metric_selected_version_span = []
        self._metric_selected_token_lag_sum = 0.0
        self._metric_selected_versioned_tokens = 0
        self._metric_selected_samples = 0
        self._metric_selected_versioned_samples = 0
        self._metric_aborted_groups = self._metric_stale_groups = 0
        return metrics


# ============================ multi policy buffer =============================


class DefaultMultiDataBuffer(DataBuffer):
    """One plain ``DefaultDataBuffer`` per policy model, composed.

    Each policy consumes at its own pace, so each gets its own capacity, staleness accounting and
    metrics, and the single-policy buffer stays untouched.
    """

    def __init__(self, input: DataBufferConstructorInput):
        assert input.sample_mixer is None, "--sample-mixer-ratios is not supported with multi-policy training"
        paths = _parse_data_buffer_paths(input.args.custom_async_data_buffer_path_per_model)
        model_ids = resolve_megatron_config(input.args).model_ids
        assert not (unknown := sorted(set(paths) - set(model_ids))), (
            f"{DATA_BUFFER_PATH_PER_MODEL_FLAG} names {unknown}, which train no policy of this run "
            f"({sorted(model_ids)})"
        )
        self._inners: dict[str, DataBuffer] = {
            model_id: (load_function(paths.get(model_id)) or DefaultDataBuffer)(
                replace(input, trainer_model_id=model_id)
            )
            for model_id in model_ids
        }

    async def put(self, input: DataBufferInput) -> None:
        # TODO: a full inner blocks the one producer for every policy; give each policy its own dispatcher
        for trainer_model_id, entry in _split_by_trainer_model_id(input).items():
            await self._inner_of(trainer_model_id).put(entry)

    async def get(self, trainer_model_id: str | None = None, **context) -> DataBufferInput:
        return await self._inner_of(trainer_model_id).get(trainer_model_id=trainer_model_id, **context)

    def get_metrics(self, trainer_model_id: str | None = None) -> dict[str, float]:
        return self._inner_of(trainer_model_id).get_metrics(trainer_model_id=trainer_model_id)

    def report_pool(self, event: str, *, trainer_model_id: str | None = None, **details) -> None:
        self._inner_of(trainer_model_id).report_pool(event, trainer_model_id=trainer_model_id, **details)

    def _inner_of(self, trainer_model_id: str | None) -> DataBuffer:
        assert trainer_model_id in self._inners, (
            f"trainer_model_id {trainer_model_id!r} trains no policy of this run ({sorted(self._inners)}), so "
            f"its groups would queue up in a buffer nobody drains"
        )
        return self._inners[trainer_model_id]


# TODO: a policy absent from a trajectory shortens its group below n_samples_per_prompt, which the drain refuses
def _parse_data_buffer_paths(values: Iterable[str] | None) -> dict[str, str]:
    ans: dict[str, str] = {}
    for value in values or []:
        model_id, separator, path = value.partition("=")
        model_id, path = model_id.strip(), path.strip()
        if not separator or not model_id or not path:
            raise ValueError(f"Invalid {DATA_BUFFER_PATH_PER_MODEL_FLAG} entry {value!r}; expected MODEL_ID=PATH.")
        if model_id in ans:
            raise ValueError(f"Duplicate model id {model_id!r} in {DATA_BUFFER_PATH_PER_MODEL_FLAG}.")
        ans[model_id] = path
    return ans


def _split_by_trainer_model_id(input: DataBufferInput) -> dict[str, DataBufferInput]:
    trainer_model_ids = list(dict.fromkeys(sample.trainer_model_id for sample in iter_samples(input.group)))
    assert None not in trainer_model_ids, (
        f"a multi policy run routes every group by the policy it belongs to, so the generate function must stamp "
        f"every sample with its trainer_model_id, but this group carries {trainer_model_ids}"
    )
    return {
        trainer_model_id: DataBufferInput(
            prompt_group=input.prompt_group, group=_filter_group(input.group, trainer_model_id=trainer_model_id)
        )
        for trainer_model_id in trainer_model_ids
    }


def _filter_group(group: Group, *, trainer_model_id: str) -> Group:
    ans: Group = []
    for item in group:
        if isinstance(item, list):
            if kept := [sample for sample in item if sample.trainer_model_id == trainer_model_id]:
                ans.append(kept)
        else:
            if item.trainer_model_id == trainer_model_id:
                ans.append(item)
    return ans
