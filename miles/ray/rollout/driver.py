"""CPU orchestration for fixed-policy rollouts on externally owned engines."""

import logging

from miles.ray.placement_group import create_rollout_components
from miles.utils.async_utils import Disposer
from miles.utils.orchestration_utils import init_orchestration_script

logger = logging.getLogger(__name__)


async def run_external_rollout_only(args, *, disposer: Disposer) -> None:
    assert args.debug_rollout_only and args.rollout_external
    assert not args.fully_async, "External rollout-only mode uses the rollout function's own concurrency"
    assert not args.colocate and not args.offload_rollout, "Shared engines must stay resident"
    assert not args.check_weight_update_equal, "Shared rollout-only clients must not modify engine weights"
    assert not args.use_critic and args.eval_interval is None, "Use a dedicated evaluation or training driver"
    assert args.load_debug_rollout_data is None, "External rollout-only mode requires live generation"
    init_orchestration_script(args, disposer=disposer)
    inference_controller, rollout_executor, _ = await create_rollout_components(args)
    disposer.add(inference_controller, rollout_executor)
    start = args.start_rollout_id or 0
    await rollout_executor.load(start - 1)
    logger.info("External rollout-only CPU driver ready; no trainer or local GPU actors were created")
    for rollout_id in range(start, args.num_rollout):
        await inference_controller.prepare_rollout(rollout_id)
        await rollout_executor.generate_only(rollout_id)
        if args.save is not None:
            await rollout_executor.save(rollout_id)
        if args.debug_exit_after_rollout is not None and rollout_id - start + 1 >= args.debug_exit_after_rollout:
            break
