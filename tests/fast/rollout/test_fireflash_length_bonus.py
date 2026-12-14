from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

from miles.ray.rollout.train_data_conversion import _post_process_rewards
from miles.rollout.filter_hub.base_types import FilterOutput
from miles.rollout.filter_hub.fireflash_length_bonus import (
    FIREFLASH_DYNAMIC_FILTER_PATH,
    apply_fireflash_dynamic_filter,
    shape_rewards_with_fireflash,
    validate_fireflash_args,
)
from miles.utils.types import Sample


def test_fireflash_binary_shaping_preserves_raw_rewards_and_never_penalizes_long_pass() -> None:
    s_short = Sample(group_index=0, index=0, reward=1.0, response_length=100, loss_mask=[1] * 100)
    s_long = Sample(group_index=0, index=1, reward=1.0, response_length=300, loss_mask=[1] * 300)
    s_fail = Sample(group_index=0, index=2, reward=0.0, response_length=50, loss_mask=[1] * 50)
    args = Namespace(
        fireflash_length_bonus_max=0.4,
        fireflash_success_offset=False,
        reward_key=None,
        advantage_estimator="grpo",
        rewards_normalization=False,
    )
    raw, shaped = _post_process_rewards(args, [s_short, s_long, s_fail], None, prompt_group_sizes=[3])
    assert raw == [1.0, 1.0, 0.0]
    assert shaped == pytest.approx([1.2, 1.0, 0.0])

    args_norm = Namespace(
        **{**vars(args), "rewards_normalization": True, "grpo_std_normalization": False, "quantile_k": None}
    )
    raw_norm, adv = _post_process_rewards(args_norm, [s_short, s_long, s_fail], None, prompt_group_sizes=[3])
    assert raw_norm == [1.0, 1.0, 0.0]
    assert adv[0] > adv[1] > 0.0 > adv[2]
    assert sum(adv) == pytest.approx(0.0, abs=1e-6)


def test_fireflash_success_offset_and_compacted_rollout_siblings() -> None:
    # Rollout 100 is split into two compacted samples (40 + 60 = 100 trainable tokens) plus a removed sibling.
    c1a = Sample(
        group_index=1, index=10, rollout_id=100, reward=1.0, response_length=80, loss_mask=[1] * 40 + [0] * 40
    )
    c1b = Sample(
        group_index=1, index=10, rollout_id=100, reward=1.0, response_length=80, loss_mask=[1] * 60 + [0] * 20
    )
    c1_removed = Sample(
        group_index=1,
        index=10,
        rollout_id=100,
        reward=1.0,
        response_length=500,
        loss_mask=[1] * 500,
        remove_sample=True,
    )
    c2 = Sample(group_index=1, index=11, rollout_id=101, reward=1.0, response_length=300, loss_mask=[1] * 300)
    c3 = Sample(group_index=1, index=12, rollout_id=102, reward=0.8, response_length=90, loss_mask=[1] * 90)
    args = Namespace(fireflash_length_bonus_max=0.2, fireflash_success_offset=True, reward_key=None)

    shaped = shape_rewards_with_fireflash(
        args,
        [c1a, c1b, c1_removed, c2, c3],
        [1.0, 1.0, 1.0, 1.0, 0.8],
        [[0, 1, 2, 3, 4]],
    )
    # Rollout 100 len=100 vs mean_pass_len=200 -> 1.5 + 0.2 * 0.5 = 1.6; Rollout 101 -> 1.5; partial 0.8 -> 0.4
    assert shaped == pytest.approx([1.6, 1.6, 1.6, 1.5, 0.4])


def test_fireflash_dynamic_filter_reuses_zero_std_and_retains_length_diverse_all_pass() -> None:
    mixed_group = [
        Sample(group_index=0, index=0, reward=0.0, response_length=100),
        Sample(group_index=0, index=1, reward=1.0, response_length=100),
    ]
    fail_group = [
        Sample(group_index=1, index=2, reward=0.0, response_length=100),
        Sample(group_index=1, index=3, reward=0.0, response_length=250),
    ]
    pass_narrow = [
        Sample(group_index=2, index=4, reward=1.0, response_length=100),
        Sample(group_index=2, index=5, reward=1.0, response_length=110),
    ]
    # Nested multi-sample episode format: episode 0 has 40+60=100 trainable tokens, episode 1 has 200
    pass_spread_nested = [
        [
            Sample(group_index=3, rollout_id=20, reward=1.0, response_length=80, loss_mask=[1] * 40 + [0] * 40),
            Sample(group_index=3, rollout_id=20, reward=1.0, response_length=80, loss_mask=[1] * 60 + [0] * 20),
        ],
        [Sample(group_index=3, rollout_id=21, reward=1.0, response_length=200, loss_mask=[1] * 200)],
    ]

    args_off = Namespace(
        reward_key=None,
        fireflash_length_bonus_max=0.2,
        fireflash_all_pass_keep_prob=0.0,
        fireflash_all_pass_len_ratio=1.25,
        seed=42,
    )
    assert apply_fireflash_dynamic_filter(args_off, []) == FilterOutput(keep=False, reason="empty_group")
    assert apply_fireflash_dynamic_filter(args_off, mixed_group) == FilterOutput(keep=True)
    assert apply_fireflash_dynamic_filter(args_off, fail_group) == FilterOutput(keep=False, reason="zero_std_0.0")
    assert apply_fireflash_dynamic_filter(args_off, pass_spread_nested) == FilterOutput(
        keep=False, reason="zero_std_1.0"
    )

    args_on = Namespace(**{**vars(args_off), "fireflash_all_pass_keep_prob": 1.0})
    assert apply_fireflash_dynamic_filter(args_on, fail_group) == FilterOutput(keep=False, reason="zero_std_0.0")
    assert apply_fireflash_dynamic_filter(args_on, pass_narrow) == FilterOutput(keep=False, reason="zero_std_1.0")
    assert apply_fireflash_dynamic_filter(args_on, pass_spread_nested) == FilterOutput(keep=True)


def test_validate_fireflash_args_auto_replaces_plain_zero_std_filters_and_preserves_custom() -> None:
    for stock_filter in (
        None,
        "miles.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std",
        "miles.rollout.filter_hub.common_filters.apply_reward_nonzero_std_filter",
    ):
        args = Namespace(
            fireflash_length_bonus_max=0.2,
            fireflash_all_pass_keep_prob=0.2,
            fireflash_all_pass_len_ratio=1.25,
            dynamic_sampling_filter_path=stock_filter,
        )
        validate_fireflash_args(args)
        assert args.dynamic_sampling_filter_path == FIREFLASH_DYNAMIC_FILTER_PATH

    # Custom user filter is preserved untouched
    custom_args = Namespace(
        fireflash_length_bonus_max=0.2,
        fireflash_all_pass_keep_prob=0.2,
        fireflash_all_pass_len_ratio=1.25,
        dynamic_sampling_filter_path="my_pkg.filters.custom_filter",
    )
    validate_fireflash_args(custom_args)
    assert custom_args.dynamic_sampling_filter_path == "my_pkg.filters.custom_filter"

    # Rejects keep_prob > 0 without positive length_bonus_max, and out-of-range parameters
    with pytest.raises(ValueError, match="--fireflash-length-bonus-max > 0"):
        validate_fireflash_args(
            Namespace(
                fireflash_length_bonus_max=0.0,
                fireflash_all_pass_keep_prob=0.2,
                fireflash_all_pass_len_ratio=1.25,
                dynamic_sampling_filter_path=None,
            )
        )
    with pytest.raises(ValueError, match="--fireflash-all-pass-len-ratio"):
        validate_fireflash_args(
            Namespace(
                fireflash_length_bonus_max=0.2,
                fireflash_all_pass_keep_prob=0.2,
                fireflash_all_pass_len_ratio=0.8,
                dynamic_sampling_filter_path=None,
            )
        )
