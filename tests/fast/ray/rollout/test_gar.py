import math
from types import SimpleNamespace

import pytest
import torch

from miles.ray.rollout.gar import (
    redistribute_group_advantages_gar,
    resolve_gar_reward_and_factor,
    validate_gar_args,
)


def test_gar_sum_preserving_and_lambda_cap_recenter():
    raw = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    adv = (raw - raw.mean()) / raw.std()
    pos_sum = float(adv[adv > 0].sum())

    uncapped = redistribute_group_advantages_gar(
        adv, [1.0, 0.25, 0.25, 0.25, None, None, None, None], factor_min=0.2, factor_max=2.0
    )
    assert math.isclose(float(uncapped.sum()), 0.0, abs_tol=1e-5)
    assert math.isclose(float(uncapped[uncapped > 0].sum()), pos_sum, rel_tol=1e-5)

    capped = redistribute_group_advantages_gar(
        adv,
        [1.0, 0.25, 0.25, 0.25, None, None, None, None],
        factor_min=0.2,
        factor_max=2.0,
        max_scale_lambda=1.5,
    )
    assert float(capped[0]) < float(uncapped[0])
    assert float(capped[0]) > float(capped[1])
    assert math.isclose(float(capped.sum()), 0.0, abs_tol=1e-5)


def test_gar_cheat_zeroing_and_arg_validation():
    assert resolve_gar_reward_and_factor(0.0, 1.0) == (0.0, None)
    eff, fac = resolve_gar_reward_and_factor(0.7, 1.0)
    assert eff == 1.0 and math.isclose(fac, 0.7)

    validate_gar_args(SimpleNamespace(gar_factor_min=0.25, gar_factor_max=2.0, gar_max_scale_lambda=1.5))
    with pytest.raises(ValueError):
        validate_gar_args(SimpleNamespace(gar_factor_min=0.25, gar_factor_max=2.0, gar_max_scale_lambda=0.8))
