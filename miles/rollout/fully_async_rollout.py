"""Fully asynchronous rollout generation.

A persistent background worker keeps up to ``rollout_batch_size`` prompt groups in
flight at all times; each training step only drains already-completed groups from the
data buffer (see ``fully_async_data_buffer.py``). Rollout production and training
consumption run in parallel, so per-iteration wall time moves from
``rollout_time + train_time`` toward ``max(rollout_time, train_time)``.

Selected by ``train_async.py --fully-async``, which requires the class-based
rollout API (the default; incompatible with ``MILES_USE_LEGACY_ROLLOUT_V1=1``).

Evaluation targets whatever ``GenerateState`` ``RolloutManager`` passes via
``RolloutFnEvalInput.generate_state`` (see ``miles/rollout/checkpoint_eval.py``
for how the dedicated-fleet state is built). When unset, eval shares the
rollout engines, pausing producer submissions for the duration of the
(blocking) eval.
"""

import asyncio
import logging
import os
from dataclasses import replace

import torch

from miles.backends.megatron_utils.megatron_config import resolve_megatron_config
from miles.rollout.base_types import (
    BaseRolloutFn,
    RolloutFnConstructorInput,
    RolloutFnEvalInput,
    RolloutFnEvalOutput,
    RolloutFnInput,
    RolloutFnOutput,
    RolloutFnTrainInput,
    RolloutFnTrainOutput,
)
from miles.rollout.fully_async_data_buffer import (
    DataBuffer,
    DataBufferConstructorInput,
    DataBufferInput,
    DefaultDataBuffer,
    DefaultMultiDataBuffer,
    Group,
    add_data_buffer_arguments,
    first_sample,
)
from miles.rollout.generate_utils.sample_utils import reward_log_summary, sample_text_preview
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState, generate_and_rm_group
from miles.rollout.inference_rollout.inference_rollout_eval import run_eval_datasets
from miles.rollout.sample_mixer import SampleMixer
from miles.rollout.submission_scheduler import make_submission_scheduler
from miles.utils.function_registry import load_function
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

NO_PROGRESS_WARN_SECS = 30.0


class FullyAsyncRolloutFn(BaseRolloutFn):
    """Continuous rollout generation decoupled from training steps.

    The worker runs as a long-lived task on the shared rollout event loop, created
    lazily on the first train call. Which finished groups reach training is the
    data buffer's call (see ``fully_async_data_buffer.py``); this class assembles
    what it hands back into a batch.
    """

    add_arguments = staticmethod(add_data_buffer_arguments)

    def __init__(self, input: RolloutFnConstructorInput):
        super().__init__(input)
        self.args = input.args
        self.data_source = input.data_source
        self.state = GenerateState(input.args)
        # default to sample level backfill for fully async rollout
        self._scheduler = make_submission_scheduler(input.args, default="sample")
        assert input.args.async_unused_samples_handler in ("retry", "drop")
        # applied to every group we do not train on; "drop" discards instead of recycling
        self._handle_unused = (
            self._recycle if input.args.async_unused_samples_handler == "retry" else (lambda prompt_group: None)
        )
        self._sample_filter = load_function(input.args.rollout_sample_filter_path)
        self._worker: asyncio.Task | None = None
        self._eval_prompt_dataset_cache: dict = {}
        self._producer_resumed = asyncio.Event()
        self._producer_resumed.set()
        self._output: DataBuffer | None = None
        self._published_versions: dict[str | None, int] = {}
        self._last_train_rollout_id: int | None = None
        self._sample_mixer: SampleMixer | None = SampleMixer.from_args(input.args)

    def set_weight_version(self, version: int, trainer_model_id: str | None = None) -> None:
        self._published_versions[trainer_model_id] = version
        if self._output is not None:
            self._output.report_pool("weight_published", current_version=version, trainer_model_id=trainer_model_id)

    def _current_step_id(self, prompt_group: list[Sample]) -> int:
        model_id = prompt_group[0].trainer_model_id if prompt_group else None
        if model_id in self._published_versions:
            return self._published_versions[model_id]
        if self._published_versions:
            return max(self._published_versions.values())
        if self._last_train_rollout_id is not None:
            return self._last_train_rollout_id
        return int(getattr(self.args, "start_rollout_id", 0) or 0)

    async def __call__(self, input: RolloutFnInput) -> RolloutFnOutput:
        if input.evaluation:
            return await self._call_eval(input)
        self._last_train_rollout_id = input.rollout_id
        if input.weight_version is not None:
            prev_ver = self._published_versions.get(input.trainer_model_id)
            if prev_ver is None or input.weight_version > prev_ver:
                self._published_versions[input.trainer_model_id] = input.weight_version
        if self._worker is None:
            default_buffer_cls = (
                DefaultMultiDataBuffer if resolve_megatron_config(self.args).is_multi_policy else DefaultDataBuffer
            )
            buffer_cls = load_function(self.args.custom_async_data_buffer_path) or default_buffer_cls
            self._output = buffer_cls(
                DataBufferConstructorInput(
                    args=self.args,
                    unused_handler_fn=self._handle_unused,
                    sample_mixer=self._sample_mixer,
                )
            )
            for model_id, version in self._published_versions.items():
                self._output.report_pool("weight_published", current_version=version, trainer_model_id=model_id)
            self._worker = asyncio.create_task(self._worker_loop())
            logger.info("Started fully-async rollout worker")
        return await self._drain(input)

    def save(self, rollout_id: int) -> None:
        if self._sample_mixer is None or not getattr(self.args, "save", None):
            return
        path = os.path.join(self.args.save, f"rollout/sample_mixer_state_dict_{rollout_id}.pt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self._sample_mixer.state_dict(), path)

    def load(self, rollout_id: int | None = None) -> None:
        if self._sample_mixer is None or not getattr(self.args, "load", None):
            return
        path = os.path.join(self.args.load, f"rollout/sample_mixer_state_dict_{rollout_id}.pt")
        if not os.path.exists(path):
            logger.info(f"Sample mixer state dict {path} not found; starting with fresh online estimates.")
            return
        self._sample_mixer.load_state_dict(torch.load(path, weights_only=False))
        logger.info(f"Loaded sample mixer state dict from {path}")

    async def dispose(self) -> None:
        if (worker := self._worker) is None:
            return
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_end_worker(worker), worker.get_loop()))

    async def _call_eval(self, input: RolloutFnEvalInput) -> RolloutFnOutput:
        if input.generate_state is not None:
            results = await run_eval_datasets(input.generate_state, self._eval_prompt_dataset_cache)
            return RolloutFnEvalOutput(data=results)

        logger.info("Pausing fully-async producer submissions for shared-engine eval")
        self._producer_resumed.clear()
        try:
            results = await run_eval_datasets(self.state, self._eval_prompt_dataset_cache)
        finally:
            self._producer_resumed.set()
            logger.info("Resumed fully-async producer submissions after eval")
        return RolloutFnEvalOutput(data=results)

    # -------------------------- producer --------------------------

    def _max_in_flight_groups(self) -> int:
        if (x := self.args.async_max_concurrent_samples) is not None:
            # Whole groups are submitted, so the sample budget floors to a group count.
            return max(1, x // self.args.n_samples_per_prompt)
        return self.args.rollout_batch_size

    def _submit_one_group(self) -> tuple[asyncio.Task, tuple[list[Sample], str | None, float | None]]:
        domain: str | None = None
        dispatch_time: float | None = None
        if self._sample_mixer is not None:
            if not hasattr(self.data_source, "get_samples_for_domain"):
                raise RuntimeError(
                    f"--sample-mixer-ratios requires a DataSource implementing get_samples_for_domain, "
                    f"got {type(self.data_source).__name__}"
                )
            domain = self._sample_mixer.select_domain_for_dispatch(group_budget=self._max_in_flight_groups())
            samples = self.data_source.get_samples_for_domain(domain, 1)
            dispatch_time = self._sample_mixer.on_dispatch(domain)
        else:
            samples = self.data_source.get_samples(1)
        self._scheduler.on_submit(samples)
        [prompt_group] = samples
        task = asyncio.create_task(self._generate_group(prompt_group, domain=domain, dispatch_time=dispatch_time))
        return task, (prompt_group, domain, dispatch_time)

    async def _generate_group(
        self,
        prompt_group: list[Sample],
        *,
        domain: str | None = None,
        dispatch_time: float | None = None,
    ) -> DataBufferInput:
        result = await generate_and_rm_group(
            self.state,
            prompt_group,
            sampling_params=self.state.sampling_params.copy(),
            evaluation=False,
            sample_done_callback=self._scheduler.sample_done_callback,
            rollout_id=self._current_step_id(prompt_group),
        )
        return DataBufferInput(prompt_group=prompt_group, group=result, domain=domain, dispatch_time=dispatch_time)

    async def _worker_loop(self) -> None:
        active: dict[asyncio.Task, tuple[list[Sample], str | None, float | None]] = {}
        while True:
            await self._producer_resumed.wait()
            while self._scheduler.has_capacity(pending_groups=len(active), group_budget=self._max_in_flight_groups()):
                task, meta = self._submit_one_group()
                active[task] = meta
            done, _ = await self._scheduler.wait_for_progress(set(active))
            for task in done:
                prompt_group, domain, dispatch_time = active.pop(task)
                entry = self._collect_group_result(task, prompt_group, domain=domain, dispatch_time=dispatch_time)
                await self._output.put(entry)

    def _collect_group_result(
        self,
        task: asyncio.Task,
        prompt_group: list[Sample],
        *,
        domain: str | None = None,
        dispatch_time: float | None = None,
    ) -> DataBufferInput:
        if not task.cancelled():
            return task.result()

        logger.warning(
            "Rollout group was cancelled; marking samples aborted: indices=%s",
            [sample.index for sample in prompt_group],
        )
        return DataBufferInput(
            prompt_group=prompt_group,
            group=[replace(sample, status=Sample.Status.ABORTED) for sample in prompt_group],
            domain=domain,
            dispatch_time=dispatch_time,
        )

    # -------------------------- consumer --------------------------

    async def _next_group(self, *, current_version: int | None, trainer_model_id: str | None) -> DataBufferInput:
        queue_get = asyncio.create_task(
            self._output.get(current_version=current_version, trainer_model_id=trainer_model_id)
        )
        try:
            while True:
                done, _ = await asyncio.wait(
                    {queue_get, self._worker},
                    return_when=asyncio.FIRST_COMPLETED,
                    timeout=NO_PROGRESS_WARN_SECS,
                )
                # Checked before the queue: the worker loop never returns normally, so a
                # dead worker fails the step now instead of after its backlog drains.
                if self._worker in done:
                    if self._worker.cancelled():
                        raise RuntimeError("fully-async rollout was disposed while a step waited for groups")
                    self._worker.result()
                    raise RuntimeError("fully-async rollout worker exited without an exception")
                if queue_get in done:
                    return queue_get.result()
                logger.warning(f"No completed rollout groups for {NO_PROGRESS_WARN_SECS}s")
        finally:
            if not queue_get.done():
                queue_get.cancel()

    async def _drain(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput:
        args = self.args
        assert args.rollout_global_dataset

        target_data_size = args.rollout_batch_size
        data: list[Group] = []
        do_print = True
        if getattr(args, "save_debug_rollout_data", None) is not None:
            try:
                from miles.ray.rollout.debug_data import load_debug_rollout_groups

                resumed_groups = await asyncio.to_thread(
                    load_debug_rollout_groups,
                    args,
                    rollout_id=input.rollout_id,
                    max_groups=target_data_size,
                    trainer_model_id=input.trainer_model_id,
                )
                if resumed_groups:
                    data.extend(resumed_groups)
                    do_print = False
            except Exception as exc:
                logger.warning(
                    "Failed to reload incremental debug rollout groups for rollout_id=%s: %s",
                    input.rollout_id,
                    exc,
                )

        self._output.report_pool(
            "batch_start",
            rollout_id=input.rollout_id,
            trainer_model_id=input.trainer_model_id,
            batch_groups=len(data),
            batch_target_groups=target_data_size,
        )

        while len(data) < target_data_size:
            entry = await self._next_group(
                current_version=input.weight_version, trainer_model_id=input.trainer_model_id
            )
            assert len(entry.group) == args.n_samples_per_prompt

            if do_print:
                sample = first_sample(entry.group)
                logger.info(
                    "First rollout sample: text_preview=%s, label=%s, reward_summary=%s",
                    sample_text_preview(sample),
                    str(sample.label)[:100],
                    reward_log_summary(sample.reward),
                )
                do_print = False

            data.append(entry.group)
            if getattr(args, "save_debug_rollout_data", None) is not None:
                try:
                    from miles.ray.rollout.debug_data import save_debug_rollout_group

                    await asyncio.to_thread(
                        save_debug_rollout_group,
                        args,
                        entry.group,
                        rollout_id=input.rollout_id,
                        group_idx=len(data) - 1,
                        trainer_model_id=input.trainer_model_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to save incremental debug rollout group %d for rollout_id=%s: %s",
                        len(data) - 1,
                        input.rollout_id,
                        exc,
                    )
            self._output.report_pool(
                "batch_progress",
                rollout_id=input.rollout_id,
                trainer_model_id=input.trainer_model_id,
                batch_groups=len(data),
            )

        sample = first_sample(data[-1])
        logger.info(
            "Finish rollout: text_preview=%s, label=%s, reward_summary=%s",
            sample_text_preview(sample),
            str(sample.label)[:100],
            reward_log_summary(sample.reward),
        )

        data.sort(key=lambda group: first_sample(group).index)

        if self._sample_filter is not None:
            self._sample_filter(args, data)

        self._output.report_pool(
            "batch_ready",
            rollout_id=input.rollout_id,
            trainer_model_id=input.trainer_model_id,
            batch_groups=len(data),
        )
        return RolloutFnTrainOutput(samples=data, metrics=self._output.get_metrics(input.trainer_model_id))

    def _recycle(self, prompt_group: list[Sample]) -> None:
        for sample in prompt_group:
            sample.reset_for_retry()
        self.data_source.add_samples([prompt_group])


async def _end_worker(worker: asyncio.Task) -> None:
    worker.cancel()
    await asyncio.wait({worker})
