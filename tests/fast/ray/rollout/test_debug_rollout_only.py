from argparse import Namespace
from collections import defaultdict
from unittest.mock import AsyncMock, Mock

import pytest

from miles.ray.rollout import rollout_executor as executor_module
from miles.ray.rollout.rollout_executor import RolloutExecutor
from miles.ray.train.group import TrainerController
from miles.utils.data import RolloutDataPack, remove_rollout_data_refs, remove_train_output_refs
from miles.utils.dp_schedule import build_dp_schedule
from miles.utils.timer import Timer


@pytest.mark.parametrize("delay_split", [False, True])
@pytest.mark.parametrize("debug_rollout_only", [False, True])
async def test_rollout_only_preserves_outputs_without_training_transport(monkeypatch, delay_split, debug_rollout_only):
    executor = RolloutExecutor.__new__(RolloutExecutor)
    executor.args = Namespace(debug_rollout_only=debug_rollout_only, delay_split_train_data_by_dp=delay_split)
    executor.data_source = Namespace()
    executor._rollouts_since_publish_of_model_id = defaultdict(int)
    executor._train_parallel_configs_of_model_id = {None: {"dp_size": 48}}
    executor.custom_convert_samples_to_train_data_func = None
    executor.custom_reward_post_process_func = None
    data, metadata, metrics = [object() for _ in range(64)], {"audit": "completed"}, {"reward": 0.5}
    executor._get_rollout_data = AsyncMock(return_value=(data, metadata, metrics))
    dump, log = Mock(), Mock()
    convert = Mock(return_value={"sample_indices": list(range(64))})
    split = Mock(return_value=[])
    store = Mock()
    store.put.return_value = None
    monkeypatch.setattr(executor_module, "save_debug_rollout_data", dump)
    monkeypatch.setattr(executor_module, "log_rollout_data", log)
    monkeypatch.setattr(executor_module, "convert_samples_to_train_data", convert)
    monkeypatch.setattr(executor_module, "split_train_data_by_dp", split)
    monkeypatch.setattr(executor_module, "assert_weight_version_is_published", Mock())
    monkeypatch.setattr(executor_module.object_store, "get_instance", lambda: store)
    Timer().timers.clear()
    Timer().start_time.clear()

    pack = await executor.get(0)

    executor._get_rollout_data.assert_awaited_once_with(rollout_id=0, trainer_model_id=None)
    dump.assert_called_once_with(
        executor.args, data, rollout_id=0, evaluation=False, metadata=metadata, trainer_model_id=None
    )
    assert log.call_args.args[:4] == (0, executor.args, data, metrics)
    if debug_rollout_only:
        assert pack == RolloutDataPack()
        convert.assert_not_called()
        split.assert_not_called()
        store.put.assert_not_called()
        controller = TrainerController.__new__(TrainerController)
        controller.args = executor.args
        # Both actor-only and critic -> actor dispatch must accept the empty pack.
        values = await controller.train(0, pack)
        assert values == []
        assert await controller.train(0, pack, external_data=values) == []
        remove_train_output_refs(values)
        remove_rollout_data_refs(executor.args, pack)
        store.remove.assert_not_called()
    else:
        convert.assert_called_once()
        assert pack.sample_indices == list(range(64))
        assert split.call_count == int(not delay_split)
        assert store.put.call_count == int(delay_split)


def test_training_still_rejects_the_pilot_batch_that_cannot_align_to_dp():
    """64 samples from 48 rollouts cannot fill the required 96 microbatches."""
    args = Namespace(use_dynamic_batch_size=True, max_tokens_per_gpu=12288, balance_data=False)
    config = dict(dp_size=48, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1)
    with pytest.raises(AssertionError, match="could only produce 64 micro-batches.*need 96"):
        build_dp_schedule(
            args, config, [12288] * 64, global_batch_size=48, rollout_indices=list(range(48)) + list(range(16))
        )
