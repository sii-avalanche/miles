import itertools
import logging

from miles.rollout.filter_hub.snr_filter import group_reward_variance, snr_aware_filter, variance_metrics
from miles.utils.sample_replay_spool import cleanup_samples_replay_spool
from miles.utils.types import Sample

logger = logging.getLogger(__name__)


def postprocess_rollout_data(args, data, train_parallel_config):
    metadata = {}

    validate_compact_rollout_ids(data)

    variances = [group_reward_variance(args, group) for group in data]
    metrics = variance_metrics(variances)
    if args.snr_filter_keep_ratio is not None:
        prev_groups = list(data)
        data, snr_metrics = snr_aware_filter(args, data, variances)
        kept_ids = {id(g) for g in data}
        for g in prev_groups:
            if id(g) not in kept_ids:
                cleanup_samples_replay_spool(g)
        metrics = metrics | snr_metrics
    metadata["metrics"] = metrics

    # Recursively flatten nested list structures (groups may mix flat resumed
    # ``list[Sample]`` with nested ``list[list[Sample]]`` from multi-leaf/avacore rollouts).
    data = _flatten_samples(data)

    # Compact rollouts must not be trimmed by sample count; the schedule drops
    # whole trailing rollouts instead.
    is_compact = any(s.rollout_id is not None for s in data)

    if not args.disable_rollout_trim_samples and not is_compact:
        global_batch_size = args.global_batch_size
        if args.use_dynamic_global_batch_size:
            logger.info(f"Collected {len(data)} samples from rollout to train with dynamic global batch size")
            dynamic_global_batch_size = _compute_dynamic_global_batch_size(
                args, train_parallel_config=train_parallel_config, num_samples=len(data)
            )
            metadata["dynamic_global_batch_size"] = dynamic_global_batch_size
            global_batch_size = dynamic_global_batch_size

        if len(data) % global_batch_size != 0:
            trim_len = (len(data) // global_batch_size) * global_batch_size
            if trim_len == 0:
                raise ValueError(f"Not enough samples {len(data)} for global_batch_size {global_batch_size}")
            origin_data_length = len(data)
            cleanup_samples_replay_spool(data[trim_len:])
            data = data[:trim_len]
            logger.info(f"trim number of samples from {origin_data_length} to {trim_len}")
        logger.info(f"Final collected {len(data)} samples from rollout to train")

    return data, metadata


def validate_compact_rollout_ids(node, depth=0):
    """Require compact leaves (``list[Sample]`` at depth >= 2, >1 sibling) to
    share a non-None ``rollout_id``; default rollout shapes skip validation."""
    if isinstance(node, Sample):
        return
    assert isinstance(node, list), f"unexpected rollout output node type: {type(node).__name__}"
    if node and all(isinstance(x, Sample) for x in node):
        if depth >= 2 and len(node) > 1:
            rids = [s.rollout_id for s in node]
            missing = [i for i, r in enumerate(rids) if r is None]
            assert not missing, (
                f"Compact rollout returned {len(node)} samples but rollout_id is unset on "
                f"positions {missing}. Set Sample.rollout_id on every sibling so the loss "
                "reducer can aggregate them as one rollout instead of N."
            )
            assert len(set(rids)) == 1, f"Sibling samples from one compact rollout must share rollout_id; got {rids}."
        return
    for item in node:
        validate_compact_rollout_ids(item, depth + 1)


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


def _first_sample(group):
    return _first_sample(group[0]) if isinstance(group[0], list) else group[0]


def _nested_sample_count(group) -> int:
    if not isinstance(group, list):
        return 1
    return sum(_nested_sample_count(item) for item in group)


def _compute_dynamic_global_batch_size(args, train_parallel_config, num_samples: int) -> int:
    """Calculate dynamic global_batch_size that splits num_samples across the
    configured number of training steps.

    Strategy: global_batch_size = (num_samples // num_steps_per_rollout) rounded down
    to a multiple of dp_size, so num_samples // global_batch_size == num_steps_per_rollout
    (a single step when num_steps_per_rollout is unset).
    """
    dp_size = train_parallel_config["dp_size"]
    original_gbs = args.global_batch_size
    num_steps = args.num_steps_per_rollout or 1

    # Round down to a multiple of dp_size so each step splits evenly across dp ranks.
    dynamic_gbs = (num_samples // num_steps // dp_size) * dp_size

    if dynamic_gbs == 0:
        # Too few samples, use at least dp_size
        dynamic_gbs = dp_size
        logger.warning(
            f"num_samples={num_samples} too small for num_steps={num_steps} x dp_size={dp_size}, "
            f"using dp_size as global_batch_size"
        )

    # Calculate how many samples will be discarded
    wasted = num_samples - dynamic_gbs * num_steps

    if dynamic_gbs != original_gbs or wasted > 0:
        logger.info(
            f"Dynamic global_batch_size: {original_gbs} -> {dynamic_gbs} "
            f"(num_samples={num_samples}, dp_size={dp_size}, "
            f"num_steps={num_steps}, wasted={wasted})"
        )

    return dynamic_gbs
