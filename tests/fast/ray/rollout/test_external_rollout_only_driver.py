import asyncio
from argparse import Namespace
from unittest.mock import AsyncMock, Mock

import pytest

from miles.ray.rollout import driver


@pytest.mark.parametrize("save", [None, "/tmp/rollout-checkpoint"])
def test_external_driver_generates_without_trainer_and_only_saves_configured_checkpoint(monkeypatch, save):
    args = Namespace(
        debug_rollout_only=True,
        rollout_external=True,
        fully_async=False,
        colocate=False,
        offload_rollout=False,
        check_weight_update_equal=False,
        use_critic=False,
        eval_interval=None,
        load_debug_rollout_data=None,
        start_rollout_id=None,
        num_rollout=1,
        save=save,
        debug_exit_after_rollout=None,
    )
    controller, executor, disposer = AsyncMock(), AsyncMock(), Mock()
    monkeypatch.setattr(driver, "init_orchestration_script", Mock())
    monkeypatch.setattr(driver, "create_rollout_components", AsyncMock(return_value=(controller, executor, None)))

    asyncio.run(driver.run_external_rollout_only(args, disposer=disposer))

    executor.load.assert_awaited_once_with(-1)
    controller.prepare_rollout.assert_awaited_once_with(0)
    executor.generate_only.assert_awaited_once_with(0)
    controller.start_update_weights.assert_not_called()
    if save is None:
        executor.save.assert_not_called()
    else:
        executor.save.assert_awaited_once_with(0)
    disposer.add.assert_called_once_with(controller, executor)
