import ast
import asyncio
import copy
import gc
import json
import logging
import os
import time
from argparse import Namespace
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import replace
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
import pybase64
from ava_core.config import interpolated, launch_converter
from ava_core.core import Schema, Trace
from ava_core.core.trace import iter_trace_nodes
from ava_core.generate.core import GenerateFunction
from ava_core.generate.core import Sample as Row
from ava_core.generate.remote_generate import RemoteOperationError
from ava_core.rewards import RewardFunction
from ava_core.rewards.core import GroupRewardFunction, Reward
from ava_core.runner import RECOVERABLE_ERRORS, Retry
from ava_core.store.core import Run
from ava_core.store.postgres import PostgresBackend

from miles.rollout.avacore_vision import training_images
from miles.rollout.fully_async_data_buffer import resolve_rollout_monitor_dir
from miles.ray.rollout.gar import resolve_gar_reward_and_factor
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_utils.rollout_topk_logprobs import (
    append_rollout_topk_logprobs,
    configure_rollout_topk_logprobs_request,
    pad_rollout_topk_logprobs,
    validate_rollout_topk_logprobs_sample,
)
from miles.rollout.generate_utils.sampling_mask import (
    append_forced_sampling_tokens,
    append_sampling_metadata,
    decode_sampling_metadata_chunk,
    forced_sampling_mask,
)
from miles.utils.lifecycle import TrajectoryLifecycle
from miles.utils.rollout_topk_logprobs import SparseTopkCandidates
from miles.utils.sample_replay_spool import spool_sample_replay_inplace
from miles.utils.sampling_mask import RolloutSamplingMask
from miles.utils.types import Sample, WeightVersionsPerCall

__all__ = ["AvaCoreRollout", "generate"]

logger = logging.getLogger(__name__)
MAX_INFRA_ATTEMPTS = 20
QUEUE_WAIT_REASONS = frozenset({"SandboxReadyTimeoutException"})


class AvaCoreRollout:
    def __init__(self, args: Namespace, config: Mapping[str, Any]) -> None:
        os.environ["SGLANG_ROUTER_URL"] = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
        os.environ["HF_CHECKPOINT"] = args.hf_checkpoint
        self.args = args
        self.config = config
        infra_retry = config.get("infra_retry") or {}
        self.infra_attempts = infra_retry.get("attempts", 1)
        self.infra_timeout = infra_retry.get("timeout")
        if (
            set(infra_retry) - {"attempts", "timeout"}
            or type(self.infra_attempts) is not int
            or not (1 <= self.infra_attempts <= MAX_INFRA_ATTEMPTS)
        ):
            raise ValueError(f"infra_retry.attempts must be an int in [1, {MAX_INFRA_ATTEMPTS}]")
        if self.infra_timeout is not None and (
            type(self.infra_timeout) not in (int, float) or not isfinite(self.infra_timeout) or self.infra_timeout <= 0
        ):
            raise ValueError("infra_retry.timeout must be finite and positive")
        if self.infra_attempts > 1 and self.infra_timeout is None:
            raise ValueError("infra_retry requires a total timeout when retries are enabled")
        conv = launch_converter()
        self.generate_fn = conv.structure(interpolated(self.config["generate"]), GenerateFunction)
        reward = interpolated(self.config["reward"])
        # AvaTrain passes the full TOML. Forward the legacy top-level table
        # to the audited scorer, including when it runs in the remote service.
        scorer = reward.get("reward") if reward["kind"] in ("remote_reward", "remote_group_reward") else reward
        if "turn_reward" in config:
            if not scorer or scorer["kind"] not in ("audited", "avaaudit", "audited_group"):
                raise ValueError("turn_reward requires an audited reward")
            if "turn_reward" in scorer:
                raise ValueError("Configure turn_reward only once")
            scorer["turn_reward"] = interpolated(config["turn_reward"])
        self.grouped = reward["kind"] in GroupRewardFunction.kinds
        self.reward_fn = conv.structure(reward, GroupRewardFunction if self.grouped else RewardFunction)
        base_scorer = scorer.get("base") if isinstance(scorer, Mapping) and isinstance(scorer.get("base"), Mapping) else scorer
        self._verifier_timeout_as_failure = bool(
            isinstance(base_scorer, Mapping) and base_scorer.get("timeout_as_failure", False)
        )
        turn_reward_raw = scorer.get("turn_reward") if isinstance(scorer, Mapping) else None
        if turn_reward_raw is not None:
            from ava_core.rewards.audited import TurnReward

            self.turn_reward_cfg = (
                turn_reward_raw
                if isinstance(turn_reward_raw, TurnReward)
                else conv.structure(turn_reward_raw, TurnReward)
            )
        else:
            self.turn_reward_cfg = None
        self.turn_reward = self.turn_reward_cfg is not None
        if self.turn_reward and args.advantage_estimator != "grpo":
            raise ValueError("turn_reward requires GRPO")
        self.recording = interpolated(self.config["record"]) if "record" in self.config else None
        self.run: asyncio.Task[Run] | None = None
        self.stack = AsyncExitStack()
        self.writes: set[asyncio.Task[None]] = set()
        self.failed_writes = 0
        self._monitor_dir: Path | None = self._init_monitor_dir()
        self._monitor_inflight: dict[str, dict[str, Any]] = {}
        self._monitor_recent_aborted: list[dict[str, Any]] = []
        self._monitor_last_flush: float = 0.0
        self._monitor_flush_pending: bool = False
        self._monitor_flush_running: bool = False
        self._monitor_flush_dirty: bool = False
        self._latest_weight_version: Any = None

    def _init_monitor_dir(self) -> Path | None:
        return resolve_rollout_monitor_dir(self.args, self.recording)

    def _monitor_sample_meta(self, sample: Sample) -> tuple[str, dict[str, Any]]:
        meta = sample.metadata or {}
        n = max(1, int(getattr(self.args, "n_samples_per_prompt", 8) or 8))
        sidx = sample.index if isinstance(sample.index, int) else -1
        gidx = sample.group_index if isinstance(sample.group_index, int) else (sidx // n if sidx >= 0 else -1)
        epoch = sample.epoch if isinstance(sample.epoch, int) else 0
        trial_id = epoch * n + (sidx % n) if sidx >= 0 else 0
        task_name = str(
            meta.get("instance_id")
            or meta.get("task_id")
            or meta.get("problem_id")
            or meta.get("id")
            or meta.get("_index")
            or (f"group_{gidx}" if gidx >= 0 else f"sample_{sidx}")
        )
        rspec = meta.get("runtime_spec")
        route = str(
            meta.get("route")
            or (rspec.get("kind") if isinstance(rspec, Mapping) else None)
            or "opensandbox"
        )
        key = f"{sidx}" if sidx >= 0 else f"{task_name}:{trial_id}:{id(sample)}"
        return key, {
            "sample_index": sidx if sidx >= 0 else None,
            "group_index": gidx if gidx >= 0 else None,
            "epoch": epoch,
            "trial_id": trial_id,
            "query_id": str(meta.get("_index", "")),
            "task_name": task_name,
            "route": route,
            "weight_version": self._latest_weight_version,
        }

    def _monitor_schedule_flush(self, *, force: bool = False) -> None:
        if self._monitor_dir is None:
            return
        now_m = time.monotonic()
        if not force and (now_m - self._monitor_last_flush) < 2.0:
            if not self._monitor_flush_pending:
                self._monitor_flush_pending = True
                try:
                    loop = asyncio.get_running_loop()
                    loop.call_later(2.0, self._monitor_flush_now)
                except Exception:
                    pass
            return
        self._monitor_flush_now()

    def _monitor_flush_now(self) -> None:
        self._monitor_flush_pending = False
        if self._monitor_dir is None:
            return
        if self._monitor_flush_running:
            self._monitor_flush_dirty = True
            return
        self._monitor_last_flush = time.monotonic()
        self._monitor_flush_running = True
        self._monitor_flush_dirty = False
        try:
            payload = {
                "ts": time.time(),
                "inflight": list(self._monitor_inflight.values()),
                "recent_aborted": list(self._monitor_recent_aborted[-64:]),
            }
            monitor_dir = self._monitor_dir

            def _write_disk() -> None:
                data = json.dumps(payload, ensure_ascii=False)
                target = monitor_dir / "inflight.json"
                tmp = monitor_dir / ".inflight.json.tmp"
                tmp.write_text(data, encoding="utf-8")
                os.replace(tmp, target)

            loop = asyncio.get_running_loop()
            fut = loop.run_in_executor(None, _write_disk)

            def _on_done(_f: Any) -> None:
                self._monitor_flush_running = False
                if self._monitor_flush_dirty:
                    self._monitor_schedule_flush()

            fut.add_done_callback(_on_done)
        except Exception:
            self._monitor_flush_running = False

    def _monitor_set_stage(
        self,
        sample: Sample,
        stage: str,
        *,
        attempt: int = 1,
        queue_waits: int = 0,
        retry_reason: str | None = None,
    ) -> None:
        if self._monitor_dir is None:
            return
        try:
            key, base = self._monitor_sample_meta(sample)
            now = time.time()
            prev = self._monitor_inflight.get(key)
            start_ts = prev["start_ts"] if prev and prev.get("start_ts") else now
            gen_end_ts = prev.get("gen_end_ts") if prev else None
            if stage == "awaiting_reward" and gen_end_ts is None:
                gen_end_ts = now
            self._monitor_inflight[key] = {
                **base,
                "stage": stage,
                "attempt": attempt,
                "queue_waits": queue_waits,
                "retry_reason": retry_reason or (prev.get("retry_reason") if prev else None),
                "start_ts": start_ts,
                "gen_end_ts": gen_end_ts,
                "updated_ts": now,
            }
            self._monitor_schedule_flush()
        except Exception:
            pass

    def _monitor_finish_sample(self, sample: Sample, *, aborted: bool = False, reason: str | None = None) -> None:
        if self._monitor_dir is None:
            return
        try:
            key, base = self._monitor_sample_meta(sample)
            prev = self._monitor_inflight.pop(key, None)
            if aborted:
                now = time.time()
                self._monitor_recent_aborted.append({
                    **(prev or base),
                    "stage": "aborted",
                    "retry_reason": reason or (prev.get("retry_reason") if prev else "aborted"),
                    "updated_ts": now,
                })
                if len(self._monitor_recent_aborted) > 96:
                    self._monitor_recent_aborted = self._monitor_recent_aborted[-64:]
            self._monitor_schedule_flush()
        except Exception:
            pass

    async def generate(
        self,
        sample: Sample,
        sampling_params: dict[str, Any],
        *,
        evaluation: bool = False,
        rollout_id: int | None = None,
    ) -> list[Sample]:
        if self.grouped:
            raise ValueError("A group reward scores whole groups; it cannot score a single sample")
        rolled = None
        abort_reason: str | None = None
        deadline = asyncio.timeout(self.infra_timeout)
        try:
            # All generation/scoring attempts share one attempt budget, deadline, and sampler slot.
            async with deadline:
                attempt = 1
                queue_waits = 0
                while True:
                    reason = None
                    try:
                        if rolled is None:
                            self._monitor_set_stage(
                                sample,
                                "retrying" if (attempt > 1 or queue_waits > 0) else "generating",
                                attempt=attempt,
                                queue_waits=queue_waits,
                            )
                            rolled = await self.rollout(
                                sample, sampling_params, evaluation=evaluation, rollout_id=rollout_id
                            )
                            if rolled is None:
                                abort_reason = "finish_reason_abort"
                                sample.status = Sample.Status.ABORTED
                                return [sample]
                            if any(
                                t.metadata.get("termination", {}).get("reason") == "sandbox_restarted"
                                for t in rolled[1]
                            ):
                                rolled, reason = None, "sandbox_restarted"
                        if rolled is not None:
                            row, traces, resolved_params = rolled
                            self._monitor_set_stage(
                                sample,
                                "awaiting_reward",
                                attempt=attempt,
                                queue_waits=queue_waits,
                            )
                            reward_t0 = time.monotonic()
                            try:
                                reward = await self.reward_fn.evaluate(traces, row)
                            except RECOVERABLE_ERRORS as reward_err:
                                v_timeout = row.get("verifier_timeout_seconds") if isinstance(row, Mapping) else None
                                reward_elapsed = time.monotonic() - reward_t0
                                _err_sig = f"{type(reward_err).__name__}: {reward_err}".lower()
                                _is_timeout_like = isinstance(reward_err, TimeoutError) or any(
                                    tok in _err_sig
                                    for tok in (
                                        "timeout",
                                        "timed out",
                                        "deadline",
                                        "status 124",
                                        "status 137",
                                        "status 143",
                                        "exit code 124",
                                        "exit code 137",
                                        "exit code 143",
                                        "disconnected",
                                        "eof",
                                        "connection closed",
                                        "readerror",
                                        "remoteprotocolerror",
                                    )
                                )
                                if (
                                    self._verifier_timeout_as_failure
                                    and _is_timeout_like
                                    and isinstance(v_timeout, (int, float))
                                    and v_timeout > 0
                                    and reward_elapsed >= max(0.0, float(v_timeout) - 1.0)
                                ):
                                    logger.warning(
                                        "AvaCore sample %s verifier ran %.1fs (>= timeout %.1fs) before %r; "
                                        "scoring 0.0 per timeout_as_failure without retrying",
                                        sample.index,
                                        reward_elapsed,
                                        float(v_timeout),
                                        reward_err,
                                    )
                                    _timeout_meta = {
                                        "verifier_reward": "0\n",
                                        "verifier_status": "timeout",
                                        "verifier_timeout_seconds": float(v_timeout),
                                    }
                                    _base_timeout = Reward(
                                        score=0.0,
                                        reason=f"Verifier exceeded its {float(v_timeout):g}-second timeout",
                                        metadata=dict(_timeout_meta),
                                    )
                                    reward = Reward(
                                        score=0.0,
                                        reason=_base_timeout.reason,
                                        components={"base": _base_timeout},
                                        metadata=_timeout_meta,
                                    )
                                else:
                                    raise
                            if attempt > 1 or queue_waits > 0:
                                logger.info(
                                    "AvaCore sample %s recovered on attempt %d (queue_waits=%d)",
                                    sample.index,
                                    attempt,
                                    queue_waits,
                                )
                            break
                    except RECOVERABLE_ERRORS as error:
                        err_msg = str(error)
                        is_transient_exec = (
                            ("RuntimeExecutionError" in err_msg or getattr(error, "error_type", "") == "RuntimeExecutionError")
                            and any(
                                sig in err_msg
                                for sig in (
                                    "Error from server (Timeout)",
                                    "websocket: bad handshake",
                                    "TLS handshake timeout",
                                    "connection reset by peer",
                                    "unexpected EOF",
                                    "response error: EOF",
                                    "returned error: 403",
                                    "returned error: 408",
                                    "returned error: 429",
                                    "returned error: 500",
                                    "returned error: 502",
                                    "returned error: 503",
                                    "returned error: 504",
                                    "--quiet-pull' failed with exit status 1",
                                )
                            )
                        )
                        if not Retry.should_retry(error) and not is_transient_exec:
                            logger.warning("AvaCore sample %s failed: %r", sample.index, error)
                            abort_reason = type(error).__name__
                            sample.status = Sample.Status.ABORTED
                            return [sample]
                        reason = (
                            "TransientRuntimeExecError"
                            if is_transient_exec and not Retry.should_retry(error)
                            else getattr(error, "error_type", type(error).__name__)
                        )
                    except RemoteOperationError as error:
                        err_msg = str(error)
                        if any(
                            sig in err_msg
                            for sig in (
                                "S3UploadFailedError",
                                "ServiceUnavailable",
                                "SlowDown",
                                "InternalError",
                                "RequestTimeout",
                            )
                        ):
                            reason = "TransientRewardStorageError"
                        else:
                            logger.warning(
                                "AvaCore sample %s failed with non-recoverable remote error: %r", sample.index, error
                            )
                            abort_reason = f"RemoteOperationError: {error}"[:120]
                            sample.status = Sample.Status.ABORTED
                            return [sample]
                    except (ValueError, UnicodeDecodeError, MemoryError) as error:
                        rolled = None
                        gc.collect()
                        logger.warning(
                            "AvaCore sample %s aborted due to stream decode/allocation error: %s: %s",
                            sample.index,
                            type(error).__name__,
                            error,
                        )
                        abort_reason = f"{type(error).__name__}: {error}"[:120]
                        sample.status = Sample.Status.ABORTED
                        return [sample]
                    if reason in QUEUE_WAIT_REASONS:
                        queue_waits += 1
                        self._monitor_set_stage(
                            sample,
                            "retrying",
                            attempt=attempt,
                            queue_waits=queue_waits,
                            retry_reason=reason,
                        )
                        sleep_s = min(15 * queue_waits, 60)
                        logger.warning(
                            "AvaCore sample %s still waiting for sandbox queue (%s, wait #%d); sleeping %ds without aborting",
                            sample.index,
                            reason,
                            queue_waits,
                            sleep_s,
                        )
                        await asyncio.sleep(sleep_s)
                        continue
                    if attempt >= self.infra_attempts:
                        logger.warning("AvaCore sample %s aborted after %d attempts: %s", sample.index, attempt, reason)
                        abort_reason = f"max_attempts({attempt}): {reason}"
                        sample.status = Sample.Status.ABORTED
                        return [sample]
                    self._monitor_set_stage(
                        sample,
                        "retrying",
                        attempt=attempt + 1,
                        queue_waits=queue_waits,
                        retry_reason=reason,
                    )
                    logger.warning(
                        "AvaCore sample %s retry %d/%d after %s", sample.index, attempt, self.infra_attempts - 1, reason
                    )
                    await asyncio.sleep(min(2 ** min(attempt, 5), 30))
                    attempt += 1
        except TimeoutError:
            if not deadline.expired():
                raise
            logger.warning("AvaCore sample %s exceeded infra_retry timeout", sample.index)
            abort_reason = "infra_retry_timeout"
            sample.status = Sample.Status.ABORTED
            return [sample]
        finally:
            if not evaluation:
                is_aborted = getattr(sample, "status", None) == Sample.Status.ABORTED
                self._monitor_finish_sample(sample, aborted=is_aborted, reason=abort_reason)
        return await self.finish(sample, row, traces, reward, resolved_params, evaluation=evaluation)

    async def generate_group(
        self,
        group: list[Sample],
        sampling_params: list[dict[str, Any]],
        state: Any,
        *,
        evaluation: bool = False,
        sample_done_callback: Any = None,
        rollout_id: int | None = None,
    ) -> list[list[Sample]] | list[Sample]:
        try:
            return await self._generate_group_impl(
                group,
                sampling_params,
                state,
                evaluation=evaluation,
                sample_done_callback=sample_done_callback,
                rollout_id=rollout_id,
            )
        except Exception as _exc:
            import traceback as _tb
            print(f"[avacore_rollout] generate_group() CRASHED: {type(_exc).__name__}: {_exc}\n{_tb.format_exc()}", flush=True)
            raise

    async def _generate_group_impl(
        self,
        group: list[Sample],
        sampling_params: list[dict[str, Any]],
        state: Any,
        *,
        evaluation: bool = False,
        sample_done_callback: Any = None,
        rollout_id: int | None = None,
    ) -> list[list[Sample]] | list[Sample]:
        sink = None if evaluation else TrajectoryLifecycle().sink
        semaphore = getattr(state, "semaphore", None) or state.generate_fn_semaphore

        async def member(sample: Sample, params: dict[str, Any]) -> tuple[Row, tuple[Trace, ...], dict] | None:
            fail_reason: str | None = None
            try:
                if sink is not None:
                    sink.attempt_start(sample)
                rolled = None
                async with semaphore:
                    if not state.aborted:
                        if sink is not None:
                            sink.gen_start(sample)
                        if not evaluation:
                            self._monitor_set_stage(sample, "generating", attempt=1)
                        deadline = asyncio.timeout(self.infra_timeout)
                        try:
                            async with deadline:
                                for attempt in range(1, self.infra_attempts + 1):
                                    if state.aborted:
                                        break
                                    reason = None
                                    try:
                                        candidate = await self.rollout(
                                            sample, params, evaluation=evaluation, rollout_id=rollout_id
                                        )
                                        if candidate is None:
                                            fail_reason = "finish_reason_abort"
                                            break
                                        if any(
                                            t.metadata.get("termination", {}).get("reason") == "sandbox_restarted"
                                            for t in candidate[1]
                                        ):
                                            reason = "sandbox_restarted"
                                        else:
                                            rolled = candidate
                                            if not evaluation:
                                                self._monitor_set_stage(sample, "awaiting_reward", attempt=attempt)
                                            if attempt > 1:
                                                logger.info(
                                                    "AvaCore sample %s recovered on attempt %d", sample.index, attempt
                                                )
                                            break
                                    except RECOVERABLE_ERRORS as error:
                                        if not Retry.should_retry(error):
                                            fail_reason = type(error).__name__
                                            logger.warning("AvaCore rollout of sample %s failed: %r", sample.index, error)
                                            break
                                        reason = getattr(error, "error_type", type(error).__name__)
                                    if attempt == self.infra_attempts:
                                        fail_reason = f"max_attempts({attempt}): {reason}"
                                        logger.warning(
                                            "AvaCore sample %s aborted after %d attempts: %s",
                                            sample.index,
                                            attempt,
                                            reason,
                                        )
                                        break
                                    if not evaluation:
                                        self._monitor_set_stage(
                                            sample, "retrying", attempt=attempt + 1, retry_reason=reason
                                        )
                                    logger.warning(
                                        "AvaCore sample %s retry %d/%d after %s",
                                        sample.index,
                                        attempt,
                                        self.infra_attempts - 1,
                                        reason,
                                    )
                                    await asyncio.sleep(min(2 ** (attempt - 1), 8))
                        except TimeoutError:
                            if not deadline.expired():
                                raise
                            fail_reason = "infra_retry_timeout"
                            logger.warning("AvaCore sample %s exceeded infra_retry timeout", sample.index)
                if sink is not None:
                    sink.attempt_end(sample)
                if rolled is None and not evaluation:
                    self._monitor_finish_sample(sample, aborted=True, reason=fail_reason or "member_aborted")
                return rolled
            finally:
                if sample_done_callback is not None:
                    sample_done_callback()

        group_abort_reason: str | None = None
        try:
            rolled = await asyncio.gather(
                *(member(sample, params) for sample, params in zip(group, sampling_params, strict=True))
            )
            if any(each is None for each in rolled):
                # miles drops a group with an aborted member, so the others are not scored.
                group_abort_reason = "sibling_aborted"
                for sample in group:
                    sample.status = Sample.Status.ABORTED
                return group
            rewards = None
            deadline = asyncio.timeout(self.infra_timeout)
            try:
                async with deadline:
                    for attempt in range(1, self.infra_attempts + 1):
                        try:
                            rewards = await self.reward_fn.evaluate([traces[0] for _, traces, _ in rolled], rolled[0][0])
                            if attempt > 1:
                                logger.info(
                                    "AvaCore group %s reward recovered on attempt %d", group[0].group_index, attempt
                                )
                            break
                        except RECOVERABLE_ERRORS as error:
                            if not Retry.should_retry(error):
                                group_abort_reason = f"reward_{type(error).__name__}"
                                logger.warning(
                                    "AvaCore group reward of group %s failed: %r", group[0].group_index, error
                                )
                                break
                            reason = getattr(error, "error_type", type(error).__name__)
                            if attempt == self.infra_attempts:
                                group_abort_reason = f"reward_max_attempts: {reason}"
                                logger.warning(
                                    "AvaCore group %s reward aborted after %d attempts: %s",
                                    group[0].group_index,
                                    attempt,
                                    reason,
                                )
                                break
                            logger.warning(
                                "AvaCore group %s reward retry %d/%d after %s",
                                group[0].group_index,
                                attempt,
                                self.infra_attempts - 1,
                                reason,
                            )
                            await asyncio.sleep(min(2 ** (attempt - 1), 8))
            except TimeoutError:
                if not deadline.expired():
                    raise
                group_abort_reason = "reward_timeout"
                logger.warning("AvaCore group %s reward exceeded infra_retry timeout", group[0].group_index)
            if rewards is None:
                for sample in group:
                    sample.status = Sample.Status.ABORTED
                return group
            return list(
                await asyncio.gather(
                    *(
                        self.finish(sample, row, traces, reward, params, evaluation=evaluation)
                        for sample, (row, traces, params), reward in zip(group, rolled, rewards, strict=True)
                    )
                )
            )
        finally:
            if not evaluation:
                for sample in group:
                    is_aborted = getattr(sample, "status", None) == Sample.Status.ABORTED
                    self._monitor_finish_sample(sample, aborted=is_aborted, reason=group_abort_reason)

    async def rollout(
        self,
        sample: Sample,
        sampling_params: dict[str, Any],
        *,
        evaluation: bool,
        rollout_id: int | None = None,
    ) -> tuple[Row, tuple[Trace, ...], dict[str, Any]] | None:
        row = Row(
            {**sample.metadata, "prompt": sample.prompt, "label": sample.label},
            key=lambda _: sample.index,
        )
        eff_temp = float(sampling_params.get("temperature", self.args.rollout_temperature))
        if not evaluation:
            if getattr(self.args, "rollout_temperature_schedule", "none") != "none":
                from miles.utils.temperature_schedule import compute_rollout_temperature

                step_hint = rollout_id
                if step_hint is None and isinstance(sample.metadata, Mapping):
                    step_hint = sample.metadata.get("rollout_id")
                if step_hint is None and self._latest_weight_version is not None:
                    wv_str = str(self._latest_weight_version)
                    if wv_str.isdigit():
                        step_hint = int(wv_str)
                eff_temp = float(
                    compute_rollout_temperature(
                        self.args,
                        step=step_hint,
                        observed_entropy=getattr(self, "_observed_entropy", None),
                    )
                )
                sampling_params = {**sampling_params, "temperature": eff_temp}
                sample.metadata["sampling_temperature"] = eff_temp
            sample.sampling_temperature = eff_temp
        replay = {
            **({"return_routed_experts": True} if self.args.use_rollout_routing_replay else {}),
            **({"return_indexer_topk": True} if getattr(self.args, "use_rollout_indexer_replay", False) else {}),
        }
        if getattr(self.args, "rollout_top_logprobs_num", 0) and not evaluation:
            request = {"sampling_params": dict(sampling_params)}
            configure_rollout_topk_logprobs_request(self.args, request)
            sampling_params = request["sampling_params"]
            replay["sampler_logprobs"] = dict(
                count=self.args.rollout_top_logprobs_num,
                temperature=eff_temp,
                top_p=self.args.rollout_top_p,
                top_k=self.args.rollout_top_k,
                mode=self.args.rollout_sampling_logprobs_mode,
            )
        if not sampling_params.get("repeat_min_count"):
            sampling_params = {
                k: v
                for k, v in sampling_params.items()
                if k not in ("repeat_min_count", "repeat_min_length", "repeat_max_length")
            }

        traces = await self.generate_fn(row, sampling_params=sampling_params, **replay)
        if not isinstance(traces, tuple) or not traces or not all(isinstance(t, Trace) for t in traces):
            raise TypeError("AvaCore generate must return a nonempty tuple of Trace objects")
        if any(
            message.metadata["finish_reason"]["type"] == "abort"
            for node in iter_trace_nodes(traces)
            for message in (node.message,)
            if "finish_reason" in message.metadata
        ):
            return None
        if (
            not evaluation
            and self.args.use_rollout_routing_replay
            and getattr(self.args, "num_experts", 0)
            and int(self.args.num_experts) <= 256
        ):
            # Compact R3 routed_experts on traces from int32 (4B) to uint8 (1B, 4x smaller) before awaiting reward/audit.
            for node in iter_trace_nodes(traces):
                for seg in node.segments:
                    if "routed_experts" in seg.metadata:
                        raw_re = seg.metadata["routed_experts"]
                        re_buf = raw_re if isinstance(raw_re, bytes) else pybase64.b64decode(raw_re)
                        arr32 = np.frombuffer(re_buf, dtype=np.int32)
                        if arr32.size == 0 or (int(arr32.min()) >= 0 and int(arr32.max()) <= 255):
                            seg.metadata["routed_experts_u8"] = arr32.astype(np.uint8).tobytes()
                            del seg.metadata["routed_experts"]
        for t in reversed(traces):
            for n in reversed(t.prefixes):
                if n.generated and "weight_version" in n.message.metadata:
                    self._latest_weight_version = n.message.metadata["weight_version"]
                    break
            if self._latest_weight_version is not None:
                break
        return row, traces, sampling_params

    async def finish(
        self,
        sample: Sample,
        row: Row,
        traces: tuple[Trace, ...],
        reward: Reward,
        sampling_params: dict[str, Any],
        *,
        evaluation: bool,
    ) -> list[Sample]:
        try:
            return await self._finish_impl(sample, row, traces, reward, sampling_params, evaluation=evaluation)
        except (RuntimeError, AssertionError) as _fatal_exc:
            import traceback as _tb
            print(
                f"[avacore_rollout] finish() FATAL: {type(_fatal_exc).__name__}: {_fatal_exc}\n{_tb.format_exc()}",
                flush=True,
            )
            raise
        except (KeyError, ValueError) as _sample_exc:
            import traceback as _tb
            print(
                f"[avacore_rollout] finish() sample {sample.index} data error ({type(_sample_exc).__name__}: {_sample_exc}); "
                f"marking sample ABORTED instead of crashing cluster:\n{_tb.format_exc()}",
                flush=True,
            )
            if getattr(self.args, "ci_test", False) or evaluation:
                raise
            sample.status = Sample.Status.ABORTED
            return [sample]
        except Exception as _exc:
            import traceback as _tb
            print(f"[avacore_rollout] finish() CRASHED: {type(_exc).__name__}: {_exc}\n{_tb.format_exc()}", flush=True)
            raise

    async def _finish_impl(
        self,
        sample: Sample,
        row: Row,
        traces: tuple[Trace, ...],
        reward: Reward,
        sampling_params: dict[str, Any],
        *,
        evaluation: bool,
    ) -> list[Sample]:
        assert any(
            node.segments for node in iter_trace_nodes(traces)
        ), "AvaCore rollouts must drive the policy through a token-level client"
        turn_scores = None
        if self.turn_reward and not evaluation:
            audit_meta = reward.metadata.get("audit") if isinstance(reward.metadata, Mapping) else None
            if isinstance(audit_meta, Mapping) and "turn_scores" in audit_meta:
                from ava_core.rewards.audited import resolve_turn_scores

                turn_scores = await asyncio.to_thread(resolve_turn_scores, traces, audit_meta)
            elif isinstance(audit_meta, Mapping) and "turn_tags" in audit_meta:
                from ava_core.rewards.audited import resolve_turn_tags

                turn_cfg = getattr(self, "turn_reward_cfg", None) or (
                    self.turn_reward if hasattr(self.turn_reward, "weight") else None
                )
                if turn_cfg is None:
                    raise ValueError("turn_reward is enabled without TurnReward configuration")
                turn_tags = await asyncio.to_thread(resolve_turn_tags, traces, audit_meta)
                turn_scores = {
                    node: turn_cfg.weight * sum(turn_cfg.tag_scores.get(t, 0.0) for t in tags)
                    for node, tags in turn_tags.items()
                }
            else:
                logger.warning(
                    "AvaCore sample %s reward has no 'audit' turn_scores (verifier_status=%r); defaulting turn_scores to 0.0",
                    sample.index,
                    reward.metadata.get("verifier_status") if isinstance(reward.metadata, Mapping) else None,
                )
                turn_scores = {}
        effective_score = reward.score
        gar_factor = None
        if not evaluation and getattr(self.args, "use_gar_redistribution", False):
            base_component = (reward.components or {}).get("base") if hasattr(reward, "components") else None
            base_score = getattr(base_component, "score", None)
            effective_score, gar_factor = resolve_gar_reward_and_factor(reward.score, base_score)
        owned: set[Trace] = set()
        samples = []
        for trace in conversation_tips(traces):
            generated = {node for node in trace.prefixes if node.generated}
            if any(not node.segments for node in generated):
                raise ValueError("Training requires token-level segments for every generated turn")
            if generated - owned:
                member_sample = copy.deepcopy(sample)
                if not evaluation:
                    resolved_temp = sampling_params.get(
                        "temperature", getattr(sample, "sampling_temperature", None)
                    )
                    if resolved_temp is not None:
                        member_sample.sampling_temperature = float(resolved_temp)
                if gar_factor is not None:
                    member_sample.metadata = dict(member_sample.metadata or {})
                    member_sample.metadata["gar_quality_factor"] = gar_factor
                samples.append(
                    await asyncio.to_thread(
                        filled,
                        self.args,
                        member_sample,
                        trace,
                        effective_score,
                        owned=set(owned),
                        turn_scores=turn_scores,
                        evaluation=evaluation,
                    )
                )
            owned.update(generated)
        if not samples:
            raise ValueError("AvaCore rollout contains no generated training tokens")
        # Release heavy R3 & Score Centering binary blobs from traces immediately after Sample extraction
        # so background local_spool / Postgres writes retain 0 bytes of replay tensors.
        for node in iter_trace_nodes(traces):
            for seg in node.segments:
                seg.metadata.pop("routed_experts", None)
                seg.metadata.pop("routed_experts_u8", None)
                seg.metadata.pop("indexer_topk", None)
            m_meta = node.message.metadata
            for k_drop in (
                "output_top_logprobs",
                "output_top_logprobs_compact",
                "output_token_sampling_mask",
                "output_token_sampling_logprobs",
                "routed_experts",
                "indexer_topk",
            ):
                m_meta.pop(k_drop, None)
        if self.recording is not None:
            write = asyncio.create_task(self.record(row, sample, traces, reward, sampling_params))
            self.writes.add(write)
            write.add_done_callback(self.writes.discard)
        else:
            _maybe_malloc_trim()
        if len(samples) > 1:
            rollout_id = sample.rollout_id if sample.rollout_id is not None else sample.index
            if rollout_id is None:
                raise ValueError("A compact AvaCore rollout needs an input index or rollout_id")
            for output in samples:
                output.rollout_id = rollout_id
        if not evaluation and getattr(self.args, "rollout_temperature_min_entropy", None) is not None:
            lps = [
                -float(lp)
                for out in samples
                if out.rollout_log_probs
                for lp in out.rollout_log_probs
                if lp is not None
            ]
            if lps:
                sample_entropy = sum(lps) / len(lps)
                prev = getattr(self, "_observed_entropy", None)
                self._observed_entropy = sample_entropy if prev is None else (0.8 * prev + 0.2 * sample_entropy)
        return samples

    async def open(self, sampling_params: dict[str, Any]) -> Run:
        assert self.recording is not None
        store = await self.stack.enter_async_context(PostgresBackend(self.recording["postgres"]))
        run = await self.stack.enter_async_context(
            store.rl_run(
                model=self.recording["model"],
                run=self.recording["run"],
                collection=self.recording.get("collection", Path(self.args.prompt_data).stem),
                collection_version=self.recording.get("collection_version"),
                sampling_params=sampling_params,
                config=self.config,
                schema=Schema(),
                resume=True,
            )
        )
        await run.update(status="running")
        return run

    async def record(
        self,
        row: Row,
        sample: Sample,
        traces: tuple[Trace, ...],
        reward: Reward,
        sampling_params: dict[str, Any],
    ) -> None:
        try:
            assert sample.epoch is not None and sample.index is not None
            n = self.args.n_samples_per_prompt
            query_id = str(sample.metadata["_index"])
            trial_id = sample.epoch * n + sample.index % n
            if self.run is None:
                self.run = asyncio.create_task(self.open(sampling_params))
            run = await self.run
            await run.create_rollout(
                query_id=query_id,
                trial_id=trial_id,
                instance=row,
                traces=traces,
                reward=reward,
                status="completed",
                metadata={
                    "weight_version": next(
                        (
                            node.message.metadata["weight_version"]
                            for node in reversed(traces[0].prefixes)
                            if node.generated and "weight_version" in node.message.metadata
                        ),
                        None,
                    ),
                    "weight_versions": [
                        v
                        for t in traces
                        for n in t.prefixes
                        if n.generated and (v := n.message.metadata.get("weight_version")) is not None
                    ],
                },
            )
        except Exception as error:
            self.failed_writes += 1
            if self.failed_writes in (1, 10, 100) or self.failed_writes % 1000 == 0:
                logger.warning(
                    "Recording rollouts to Postgres failed %d times; last error: %r",
                    self.failed_writes,
                    error,
                )
        finally:
            _maybe_malloc_trim()


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    state = input.state
    if (rollout := getattr(state, "avacore", None)) is None:
        rollout = state.avacore = AvaCoreRollout(input.args, input.args.avacore_config)
    try:
        return GenerateFnOutput(
            samples=await rollout.generate(
                input.sample,
                input.sampling_params,
                evaluation=input.evaluation,
                rollout_id=input.rollout_id,
            )
        )
    except Exception:
        logger.exception("[avacore_rollout] generate() raised an exception")
        raise


def conversation_tips(traces: tuple[Trace, ...]) -> Iterator[Trace]:
    tips = {}
    for node in iter_trace_nodes(traces):
        tips.pop(node.prev, None)
        tips[node] = None
    for trace in dict.fromkeys(traces):
        tips.pop(trace, None)
        yield trace
    yield from tips


def filled(
    args: Namespace,
    sample: Sample,
    trace: Trace,
    reward: float,
    *,
    owned: set[Trace] | None = None,
    turn_scores: dict[Trace, float] | None = None,
    evaluation: bool = False,
) -> Sample:
    owned = owned or set()
    path = trace.path_segments
    # Tool observations after the last generated token train nothing.
    segments = path[: max(i for i, segment in enumerate(path) if segment.is_generated) + 1]
    length = sum(len(segment.tokens) for segment in segments)
    prompt_length = len(segments[0].tokens)
    sample.tokens = trace.tokens[:length]
    sample.response = "".join(segment.template for segment in segments[1:])
    sample.response_length = length - prompt_length
    mask = []
    offsets = []
    for node in trace.prefixes:
        score = turn_scores.get(node, 0.0) if turn_scores is not None else 0.0
        for segment in node.segments:
            trained = segment.is_generated and node not in owned
            mask.extend([int(trained)] * len(segment.tokens))
            if turn_scores is not None:
                offsets.extend([score if trained else 0.0] * len(segment.tokens))
    sample.loss_mask = mask[prompt_length:length]
    if turn_scores is not None:
        sample.turn_advantage_offsets = offsets[prompt_length:length]
    for segment in segments:
        if segment.is_generated and (
            len(segment.log_probs) != len(segment.tokens)
            or any(value is None or not isfinite(value) for value in segment.log_probs)
        ):
            raise ValueError("Generated tokens require finite, aligned rollout logprobs")
    sample.rollout_log_probs = [
        log_prob if log_prob is not None else 0.0 for log_prob in trace.log_probs[prompt_length:length]
    ]
    spans, offset = [], 0
    for segment in segments:
        if segment.is_generated:
            spans.append((offset, offset + len(segment.tokens)))
        offset += len(segment.tokens)
    finished = [node.message for node in trace.prefixes if node.generated and "finish_reason" in node.message.metadata]
    if not evaluation and getattr(args, "rollout_top_logprobs_num", 0):
        sample = _with_sampling_metadata(args, sample, segments, finished)
        sample.validate()
        if getattr(args, "ci_test", False):
            eff_k = (
                int(sample.rollout_topk_log_probs.shape[1])
                if args.rollout_sampling_logprobs_mode == "support" and sample.rollout_topk_log_probs is not None
                else args.rollout_top_logprobs_num
            )
            validate_rollout_topk_logprobs_sample(sample, eff_k)
    for message, (start, end) in zip(finished, spans, strict=True):
        # The trace keeps log probs per token, not per call: anchor the call's weight versions to its own segment.
        versioning = ("weight_version", "weight_versions")
        sample.update_from_meta_info(args, {k: v for k, v in message.metadata.items() if k not in versioning})
        sample.weight_versions[-1] = WeightVersionsPerCall.from_meta_info(
            message.metadata | {"output_token_logprobs": [None] * (end - start)},
            output_end=end,
        )
    if args.use_rollout_routing_replay and sample.status != Sample.Status.ABORTED:
        re_segs = [s for s in segments if "routed_experts_u8" in s.metadata or "routed_experts" in s.metadata]
        assert (
            re_segs
        ), "Internal error: routing replay enabled but no routed experts returned. Perhaps some traces are not generated by the configured generate function."
        num_exp = int(getattr(args, "num_experts", 0) or 0)
        target_dtype = np.uint8 if (0 < num_exp <= 256) else (np.int16 if (0 < num_exp <= 32767) else np.int32)
        if all("routed_experts_u8" in s.metadata for s in re_segs):
            routed = np.frombuffer(b"".join(s.metadata["routed_experts_u8"] for s in re_segs), dtype=np.uint8).copy()
            if target_dtype != np.uint8:
                routed = routed.astype(target_dtype)
        else:
            decoded_parts = []
            for s in re_segs:
                if "routed_experts_u8" in s.metadata:
                    part = np.frombuffer(s.metadata["routed_experts_u8"], dtype=np.uint8).astype(target_dtype)
                else:
                    chunk = s.metadata["routed_experts"]
                    buf = chunk if isinstance(chunk, bytes) else pybase64.b64decode(chunk)
                    part = np.frombuffer(buf, dtype=np.int32)
                    if target_dtype == np.uint8 and part.size > 0 and (int(part.min()) < 0 or int(part.max()) > 255):
                        target_dtype = np.int16 if (int(part.min()) >= -32768 and int(part.max()) <= 32767) else np.int32
                        decoded_parts = [p.astype(target_dtype) for p in decoded_parts]
                    part = part.astype(target_dtype)
                decoded_parts.append(part)
            routed = decoded_parts[0] if len(decoded_parts) == 1 else np.concatenate(decoded_parts, axis=0)
        row = args.num_layers * args.moe_router_topk
        if routed.size == length * row:
            # sglang also forwarded the final token, whose routing feeds no training position
            routed = routed[: (length - 1) * row]
        sample.rollout_routed_experts = routed.reshape(length - 1, args.num_layers, args.moe_router_topk)
    if getattr(args, "use_rollout_indexer_replay", False) and sample.status != Sample.Status.ABORTED:
        if any(getattr(s, "is_generated", False) and "indexer_topk" not in s.metadata for s in segments):
            raise ValueError(
                "Inconsistent multi-turn indexer_topk: one or more generated segments lack 'indexer_topk'"
            )
        idx_segs = [s for s in segments if "indexer_topk" in s.metadata]
        assert (
            idx_segs
        ), "Internal error: indexer replay enabled but no indexer_topk returned. Perhaps some traces are not generated by the configured generate function."
        first_payload = idx_segs[0].metadata["indexer_topk"]
        _INDEXER_REF_FORMATS = ("indexer-zstd-v1", "indexer-zstd-v2")
        if isinstance(first_payload, dict) and first_payload.get("format") in _INDEXER_REF_FORMATS:
            refs = [s.metadata["indexer_topk"] for s in idx_segs]
            assert all(isinstance(r, dict) and r.get("format") in _INDEXER_REF_FORMATS for r in refs), (
                "Mixed indexer_topk manifest and binary payloads in the same trace"
            )
            if len(refs) > 1 and refs[-1]["start"] == 0 and refs[-1]["rows"] >= length - 1:
                refs = [refs[-1]]
            else:
                expected_start = refs[0]["start"]
                for r in refs:
                    assert r["start"] == expected_start, (
                        f"Non-contiguous indexer_topk refs: expected start={expected_start}, got {r['start']}"
                    )
                    expected_start += r["rows"]
                total_rows = expected_start - refs[0]["start"]
                assert refs[0]["start"] == 0 and total_rows <= length, (
                    f"Invalid indexer_topk refs coverage: start={refs[0]['start']}, total_rows={total_rows}, len(tokens)={length}"
                )
            sample.rollout_indexer_refs = refs
            sample.rollout_indexer_topk = None
        else:
            replay_dir = os.environ.get("SGLANG_INDEXER_REPLAY_DIR", "").strip()
            if replay_dir:
                raise RuntimeError(
                    f"SGLANG_INDEXER_REPLAY_DIR={replay_dir!r} is configured, but rollout returned raw inline "
                    f"indexer_topk bytes instead of an indexer-zstd-v1/v2 manifest dict (len(tokens)={length}). "
                    "Ensure SGLANG_INDEXER_REPLAY_DIR is exported to all SGLang engine workers so large indexer "
                    "tensors are written to GPFS rather than shipped through Ray Object Store."
                )
            sample.rollout_indexer_topk = _assemble_inline_indexer_topk(args, segments, length)
    sample.multimodal_train_inputs = training_images(segments)
    sample.reward = reward
    if not evaluation and sample.status != Sample.Status.ABORTED:
        spool_sample_replay_inplace(sample)
    return sample


_MALLOC_TRIM_COUNTER = 0
_MALLOC_TRIM_RUNNING = False
try:
    import ctypes as _ctypes

    _LIBC = _ctypes.CDLL("libc.so.6")
    _LIBC.malloc_trim.argtypes = (_ctypes.c_size_t,)
    _LIBC.malloc_trim.restype = _ctypes.c_int
except Exception:
    _LIBC = None


def _maybe_malloc_trim(every: int = 32) -> None:
    global _MALLOC_TRIM_COUNTER, _MALLOC_TRIM_RUNNING
    _MALLOC_TRIM_COUNTER += 1
    if _LIBC is None or _MALLOC_TRIM_RUNNING or _MALLOC_TRIM_COUNTER % every != 0:
        return
    _MALLOC_TRIM_RUNNING = True

    def _run_trim() -> None:
        global _MALLOC_TRIM_RUNNING
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass
        finally:
            _MALLOC_TRIM_RUNNING = False

    try:
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, _run_trim)
    except RuntimeError:
        _run_trim()


def _resolve_num_indexer_layers(args: Namespace, idx_segs: Sequence[Any]) -> int:
    num_idx_layers = (
        next(
            (
                int(s.metadata["indexer_topk_num_layers"])
                for s in reversed(idx_segs)
                if s.metadata.get("indexer_topk_num_layers")
            ),
            None,
        )
        or getattr(args, "rollout_indexer_topk_num_streams", None)
    )
    if num_idx_layers is None:
        ratios = getattr(args, "csa_compress_ratios", None)
        if ratios is None:
            ratios = ((getattr(args, "avacore_config", None) or {}).get("model") or {}).get("csa_compress_ratios")
        if isinstance(ratios, str):
            ratios = ast.literal_eval(ratios)
        if ratios and 4 in ratios:
            num_idx_layers = sum(1 for r in ratios if r == 4)
        else:
            num_idx_layers = int(args.num_layers)
    num_idx_layers = int(num_idx_layers)
    if num_idx_layers <= 0:
        raise ValueError(f"Invalid num_idx_layers={num_idx_layers} for indexer_topk")
    return num_idx_layers


def _assemble_inline_indexer_topk(args: Namespace, segments: Sequence[Any], length: int) -> np.ndarray:
    """Assemble multi-turn inline binary/base64 indexer_topk chunks into [length - 1, num_idx_layers, topk].

    Validates that every generated segment carries ``indexer_topk``, decodes and concatenates
    incremental per-turn chunks (honoring ``indexer_topk_start_len`` / ``indexer_topk_rows``
    from AvaCore when present, or contiguous segment token lengths), and pads ``-1`` only for
    trailing ungenerated user/tool tokens after the final assistant segment.
    """
    if length <= 1:
        raise ValueError(f"Cannot assemble indexer_topk for sequence length={length} <= 1")

    seg_spans: list[tuple[Any, int, int]] = []
    offset = 0
    for seg in segments:
        seg_len = len(seg.tokens)
        seg_spans.append((seg, offset, offset + seg_len))
        offset += seg_len

    if any(getattr(seg, "is_generated", False) and "indexer_topk" not in seg.metadata for seg, _, _ in seg_spans):
        raise ValueError("Inconsistent multi-turn indexer_topk: one or more generated segments lack 'indexer_topk'")

    idx_entries = [(seg, start, end) for seg, start, end in seg_spans if "indexer_topk" in seg.metadata]
    if not idx_entries:
        raise ValueError("Indexer replay enabled but no segment carries 'indexer_topk' metadata")

    idx_segs = [seg for seg, _, _ in idx_entries]
    last_idx_seg_end = idx_entries[-1][2]
    captured_end = last_idx_seg_end - 1
    if captured_end <= 0:
        raise ValueError(f"Invalid captured prefix length ({last_idx_seg_end}) for indexer_topk")

    num_idx_layers = _resolve_num_indexer_layers(args, idx_segs)

    seg_arrs: list[np.ndarray] = []
    for turn_i, seg in enumerate(idx_segs):
        raw_buf = seg.metadata["indexer_topk"]
        buf = raw_buf if isinstance(raw_buf, bytes) else pybase64.b64decode(raw_buf)
        if len(buf) % 4 != 0:
            raise ValueError(
                f"Turn {turn_i} indexer_topk byte length ({len(buf)}) is not divisible by 4 (int32)"
            )
        seg_arrs.append(np.frombuffer(buf, dtype=np.int32))

    concat_arr = seg_arrs[0] if len(seg_arrs) == 1 else np.concatenate(seg_arrs, axis=0)
    has_any_start_len = any("indexer_topk_start_len" in seg.metadata for seg in idx_segs)
    if has_any_start_len and not all("indexer_topk_start_len" in seg.metadata for seg in idx_segs):
        raise ValueError("Inconsistent multi-turn indexer_topk: mixed presence of 'indexer_topk_start_len'")
    has_all_rows = all("indexer_topk_rows" in seg.metadata for seg in idx_segs)

    is_full_snapshot = (
        len(idx_segs) > 1
        and idx_segs[-1].metadata.get("indexer_topk_start_len") == 0
        and (
            not has_all_rows
            or int(idx_segs[-1].metadata["indexer_topk_rows"]) in (captured_end, last_idx_seg_end)
        )
    )
    active_arr = seg_arrs[-1] if is_full_snapshot else concat_arr
    if has_all_rows:
        captured_rows = (
            int(idx_segs[-1].metadata["indexer_topk_rows"])
            if is_full_snapshot
            else sum(int(seg.metadata["indexer_topk_rows"]) for seg in idx_segs)
        )
    else:
        captured_rows = captured_end

    configured_topk = (
        getattr(args, "dsa_indexer_topk", None)
        or ((getattr(args, "avacore_config", None) or {}).get("model") or {}).get("dsa_indexer_topk")
    )
    if configured_topk is not None:
        topk = int(configured_topk)
    else:
        if captured_rows > 0 and active_arr.size % (captured_rows * num_idx_layers) == 0:
            topk = active_arr.size // (captured_rows * num_idx_layers)
        elif active_arr.size % (last_idx_seg_end * num_idx_layers) == 0:
            topk = active_arr.size // (last_idx_seg_end * num_idx_layers)
        elif len(seg_arrs) > 1 and seg_arrs[-1].size % (captured_end * num_idx_layers) == 0:
            topk = seg_arrs[-1].size // (captured_end * num_idx_layers)
        else:
            topk = active_arr.size // max(1, captured_rows * num_idx_layers)

    if topk <= 0:
        raise ValueError(
            f"Unable to resolve positive dsa_indexer_topk (got {topk}, total_ints={active_arr.size}, "
            f"captured_rows={captured_rows}, num_idx_layers={num_idx_layers})"
        )

    row_width = num_idx_layers * topk
    for turn_i, (seg, arr) in enumerate(zip(idx_segs, seg_arrs, strict=True)):
        if arr.size % row_width != 0:
            raise ValueError(
                f"Turn {turn_i} indexer_topk size ({arr.size}) is not an exact multiple of "
                f"num_idx_layers * topk ({num_idx_layers} * {topk} = {row_width})"
            )
        seg_rows = arr.size // row_width
        meta_rows = seg.metadata.get("indexer_topk_rows")
        if meta_rows is not None and int(meta_rows) != seg_rows:
            raise ValueError(
                f"Turn {turn_i} indexer_topk_rows metadata ({meta_rows}) != decoded rows ({seg_rows})"
            )

    if is_full_snapshot:
        last_rows = seg_arrs[-1].size // row_width
        if last_rows not in (captured_end, last_idx_seg_end):
            raise ValueError(
                f"Final-turn snapshot indexer_topk rows ({last_rows}) do not match captured length ({captured_end})"
            )
        assembled = seg_arrs[-1][: captured_end * row_width]
    elif has_any_start_len:
        expected_start = 0
        for turn_i, (seg, arr) in enumerate(zip(idx_segs, seg_arrs, strict=True)):
            start_len = int(seg.metadata["indexer_topk_start_len"])
            if start_len != expected_start:
                raise ValueError(
                    f"Non-contiguous indexer_topk_start_len at turn {turn_i}: "
                    f"expected {expected_start}, got {start_len}"
                )
            expected_start += arr.size // row_width
        if expected_start not in (captured_end, last_idx_seg_end):
            raise ValueError(
                f"Assembled multi-turn indexer_topk rows ({expected_start}) do not match "
                f"captured prefix/turn length ({captured_end})"
            )
        assembled = concat_arr[: captured_end * row_width]
    else:
        concat_rows = concat_arr.size // row_width
        if concat_rows in (captured_end, last_idx_seg_end):
            assembled = concat_arr[: captured_end * row_width]
        elif len(seg_arrs) > 1 and (seg_arrs[-1].size // row_width) in (captured_end, last_idx_seg_end):
            assembled = seg_arrs[-1][: captured_end * row_width]
        else:
            raise ValueError(
                f"Concatenated indexer_topk rows ({concat_rows}) do not match captured prefix/turn length ({captured_end})"
            )

    target_rows = length - 1
    if captured_end >= target_rows:
        idx_arr = assembled[: target_rows * row_width].copy()
    else:
        # Only pad -1 for trailing ungenerated user/tool tokens after the final assistant segment.
        idx_arr = np.full(target_rows * row_width, -1, dtype=np.int32)
        idx_arr[: captured_end * row_width] = assembled
    return idx_arr.reshape(target_rows, num_idx_layers, topk)


def _with_sampling_metadata(args: Namespace, sample: Sample, segments, messages) -> Sample:
    """Return a sample with native sampling metadata, leaving the input sample untouched."""
    k, mode = args.rollout_top_logprobs_num, args.rollout_sampling_logprobs_mode
    support = mode == "support"
    eff_temp = getattr(sample, "sampling_temperature", None)
    if eff_temp is None and isinstance(sample.metadata, Mapping):
        eff_temp = sample.metadata.get("sampling_temperature")
    if eff_temp is None:
        eff_temp = args.rollout_temperature
    contract = dict(
        count=args.rollout_top_logprobs_num,
        temperature=eff_temp,
        top_p=args.rollout_top_p,
        top_k=args.rollout_top_k,
        mode=args.rollout_sampling_logprobs_mode,
    )
    messages, log_probs = iter(messages), []
    result = replace(
        sample,
        response_length=0,
        rollout_log_probs=log_probs,
        rollout_topk_token_ids=None,
        rollout_topk_log_probs=None,
        rollout_sampling_mask=None if support else sample.rollout_sampling_mask,
    )
    ids_chunks: list[np.ndarray] = []
    logps_chunks: list[np.ndarray] = []
    row_map_chunks: list[np.ndarray] = []
    mask_chunks: list[RolloutSamplingMask] = []
    gen_rows_total = 0
    for segment in segments[1:]:
        if segment.is_generated:
            meta = next(messages).metadata
            if args.loss_type == "score_centering" and not support:
                if not isinstance(meta.get("output_top_logprobs"), dict):
                    raise ValueError("SC requires binary output_top_logprobs; update the server and client")
            if meta.get("sampler_logprobs") != contract:
                raise ValueError("AvaCore sampler logprobs contract missing or mismatched; update the policy client")
            if support:
                seg_mask, seg_log_probs = decode_sampling_metadata_chunk(
                    segment.tokens,
                    meta,
                    sampling_logprobs_mode=mode,
                )
                mask_chunks.append(seg_mask)
                log_probs.extend(seg_log_probs)
            else:
                log_probs.extend(segment.log_probs)
            if k:
                chunk_holder = replace(result, rollout_topk_token_ids=None, rollout_topk_log_probs=None)
                append_rollout_topk_logprobs(
                    chunk_holder,
                    meta | {"output_token_logprobs": segment.log_probs},
                    k,
                    sampling_logprobs_mode=mode,
                    allow_dynamic_width=support,
                )
                if chunk_holder.rollout_topk_token_ids is not None:
                    n_gen = int(chunk_holder.rollout_topk_token_ids.shape[0])
                    ids_chunks.append(chunk_holder.rollout_topk_token_ids)
                    logps_chunks.append(chunk_holder.rollout_topk_log_probs)
                    if n_gen > 0:
                        row_map_chunks.append(np.arange(gen_rows_total, gen_rows_total + n_gen, dtype=np.int32))
                        gen_rows_total += n_gen
        else:
            if support:
                mask_chunks.append(forced_sampling_mask(segment.tokens))
            if k:
                n_pad = len(segment.tokens)
                if n_pad > 0:
                    row_map_chunks.append(np.full(n_pad, -1, dtype=np.int32))
            log_probs.extend([0.0] * len(segment.tokens))
        result.response_length += len(segment.tokens)
    if support:
        result.rollout_sampling_mask = RolloutSamplingMask.concatenate(mask_chunks)
    if k:
        shared_row_map = np.concatenate(row_map_chunks, axis=0) if row_map_chunks else np.empty(0, dtype=np.int32)
        sample_width = max((int(c.shape[1]) for c in ids_chunks), default=k)
        if not ids_chunks:
            gen_ids = np.empty((0, sample_width), dtype=np.int32)
            gen_logps = np.empty((0, sample_width), dtype=np.float32)
        else:
            if any(c.shape[1] != sample_width for c in ids_chunks):
                ids_chunks = [
                    c
                    if c.shape[1] == sample_width
                    else np.pad(c, ((0, 0), (0, sample_width - c.shape[1])), constant_values=-1)
                    for c in ids_chunks
                ]
                logps_chunks = [
                    c
                    if c.shape[1] == sample_width
                    else np.pad(c, ((0, 0), (0, sample_width - c.shape[1])), constant_values=-np.inf)
                    for c in logps_chunks
                ]
            gen_ids = ids_chunks[0] if len(ids_chunks) == 1 else np.concatenate(ids_chunks, axis=0)
            gen_logps = logps_chunks[0] if len(logps_chunks) == 1 else np.concatenate(logps_chunks, axis=0)
        result.rollout_topk_token_ids = SparseTopkCandidates(
            length=result.response_length,
            width=sample_width,
            fill_value=-1,
            row_map=shared_row_map,
            values=gen_ids,
        )
        result.rollout_topk_log_probs = SparseTopkCandidates(
            length=result.response_length,
            width=sample_width,
            fill_value=-np.inf,
            row_map=shared_row_map,
            values=gen_logps,
        )
    return result
