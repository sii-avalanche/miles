from __future__ import annotations

from argparse import Namespace
import asyncio
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

from ava_core.core.message import ChatMessage
from ava_core.core.segment import ChatSegment
from ava_core.core.trace import Trace
from ava_core.generate.core import Sample as Row
from ava_core.rewards.audited import TurnReward, _graph, _identity
from ava_core.rewards.core import Reward
import httpx
import numpy as np
import pytest
import torch
import torch.distributed as dist

import miles.backends.training_utils.parallel as parallel_mod
from miles.backends.training_utils.data.context_parallel import get_sum_of_sample_mean
from miles.backends.training_utils.loss.hub.chunked_lm_head import chunked_train_output_processor
from miles.backends.training_utils.loss.hub.score_centering_loss import score_centering_loss_function
from miles.backends.training_utils.loss.objective import compute_advantages_and_returns
from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data
from miles.rollout.avacore_rollout import (
    AvaCoreRollout,
    _assemble_inline_indexer_topk,
    filled,
    generate as avacore_generate_fn,
)
from miles.rollout.base_types import RolloutFnConstructorInput, RolloutFnTrainInput
from miles.rollout.fully_async_data_buffer import (
    DataBufferConstructorInput,
    DataBufferInput,
    DefaultDataBuffer,
)
from miles.rollout.fully_async_rollout import FullyAsyncRolloutFn
from miles.rollout.inference_rollout.inference_rollout_common import generate_and_rm_group
from miles.router.router import MilesRouter
from miles.utils.sample_replay_spool import cleanup_samples_replay_spool, spool_sample_replay_inplace
from miles.utils.sampling_mask import RolloutSamplingMask
from miles.utils.types import Sample


class _DummyTokenizer:
    def decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) -> str:
        return "".join(f"<{int(t)}>" for t in token_ids)


class _DummyGroup:
    def __init__(self, group=None):
        self.size = 1
        self.rank = 0
        self.group = group


class _DummyParallelState:
    def __init__(self, group=None):
        self.tp = _DummyGroup(group)
        self.cp = _DummyGroup(group)
        self.intra_dp = _DummyGroup(group)
        self.intra_dp_cp = _DummyGroup(group)
        self.effective_dp = _DummyGroup(group)
        self.is_pp_last_stage = True
        self.is_ulysses_cp = False
        self.vpp_size = 1
        self.microbatch_group_size_per_vp_stage = 1


@contextmanager
def _single_rank_dist_and_parallel(monkeypatch):
    created_pg = False
    if not dist.is_initialized():
        store = dist.HashStore()
        dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
        created_pg = True
    dummy_state = _DummyParallelState(group=dist.group.WORLD)
    monkeypatch.setattr(parallel_mod, "_parallel_state", dummy_state)
    try:
        yield dummy_state
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def _encode_binary_top_logprobs(ids: np.ndarray, logps: np.ndarray) -> dict:
    rows, width = ids.shape
    return {
        "version": 1,
        "shape": [int(rows), int(width)],
        "ids_i32_le": np.ascontiguousarray(ids, dtype="<i4").tobytes(),
        "logps_f32_le": np.ascontiguousarray(logps, dtype="<f4").tobytes(),
    }


def _base_rollout_args(**overrides) -> Namespace:
    defaults = dict(
        advantage_estimator="grpo",
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        rollout_top_logprobs_num=0,
        rollout_sampling_logprobs_mode="selected",
        rollout_temperature=1.05,
        rollout_temperature_end=0.8,
        rollout_temperature_schedule="none",
        rollout_temperature_decay_start_step=0,
        rollout_temperature_decay_end_step=10,
        rollout_temperature_min_entropy=None,
        rollout_temperature_entropy_boost=0.05,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        sglang_speculative_algorithm=None,
        use_gar_redistribution=False,
        gar_factor_min=0.25,
        gar_factor_max=2.0,
        gar_max_scale_lambda=None,
        ci_test=True,
        reward_key=None,
        object_store_backend="local",
        loss_mask_max_response_len=None,
        rewards_normalization=True,
        grpo_std_normalization=True,
        quantile_k=None,
        n_samples_per_prompt=2,
        rollout_batch_size=1,
        use_dynamic_global_batch_size=False,
        global_batch_size=2,
        loss_type="score_centering",
        num_layers=2,
        moe_router_topk=2,
        num_experts=8,
        dsa_indexer_topk=None,
        csa_compress_ratios=None,
        rollout_indexer_topk_num_streams=None,
        avacore_config=None,
        partial_rollout=False,
        mask_offpolicy_in_partial_rollout=False,
        group_rm=False,
        custom_rm_path=None,
        rm_type=None,
        custom_generate_function_path=None,
        sglang_router_policy="round_robin",
        use_miles_router=False,
        sglang_enable_deterministic_inference=False,
        rollout_seed=42,
        save_debug_rollout_data=None,
        save_debug_rollout_data_max_rollout_id=None,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def _build_two_turn_trace(tok: _DummyTokenizer) -> tuple[Trace, Trace, Trace]:
    root = Trace(message=ChatMessage(role="user", content="solve"))
    seg_prompt = ChatSegment(tokens=(10, 11, 12), is_generated=False, tokenizer=tok)
    seg_gen1 = ChatSegment(
        tokens=(20, 21),
        _log_probs=(-0.2, -0.3),
        is_generated=True,
        tokenizer=tok,
    )
    turn1 = Trace(
        prev=root,
        message=ChatMessage(
            role="assistant",
            content="step1",
            metadata={"finish_reason": {"type": "stop"}, "weight_version": "4"},
        ),
        generated=True,
        segments=(seg_prompt, seg_gen1),
    )
    tool_node = Trace(
        prev=turn1,
        message=ChatMessage(role="user", content="obs1"),
        generated=False,
    )
    seg_tool = ChatSegment(tokens=(30, 31, 32), is_generated=False, tokenizer=tok)
    seg_gen2 = ChatSegment(
        tokens=(40, 41, 42),
        _log_probs=(-0.1, -0.4, -0.2),
        is_generated=True,
        tokenizer=tok,
    )
    turn2 = Trace(
        prev=tool_node,
        message=ChatMessage(
            role="assistant",
            content="step2",
            metadata={"finish_reason": {"type": "stop"}, "weight_version": "4"},
        ),
        generated=True,
        segments=(seg_tool, seg_gen2),
    )
    return turn1, turn2, turn2


def test_avacore_rollout_turn_reward_turn_tags_only_scoring():
    tok = _DummyTokenizer()
    turn1, turn2, tip = _build_two_turn_trace(tok)
    traces = (tip,)
    graph, ids = _graph(traces)

    # Audit metadata has ONLY turn_tags (no pre-projected turn_scores)
    audit_meta = {
        "source_graph_sha256": _identity(graph),
        "turn_tags": {
            ids[turn1]: ["good_step"],
            ids[turn2]: ["good_step", "bad_step"],
        },
    }
    reward = Reward(score=1.0, reason="ok", metadata={"audit": audit_meta})

    args = _base_rollout_args()
    rollout = AvaCoreRollout.__new__(AvaCoreRollout)
    rollout.args = args
    rollout.turn_reward_cfg = TurnReward(
        tag_scores={"good_step": 1.0, "bad_step": -0.4},
        weight=0.5,
    )
    rollout.turn_reward = True
    rollout.recording = None

    in_sample = Sample(index=0, group_index=0, epoch=0, prompt="solve")
    out_samples = asyncio.run(
        rollout.finish(
            in_sample,
            Row({"prompt": "solve"}, key=lambda _: 0),
            traces,
            reward,
            {"temperature": 1.05},
            evaluation=False,
        )
    )
    assert len(out_samples) == 1
    out = out_samples[0]
    # Response tokens: 2 (gen1) + 3 (tool, ungenerated) + 3 (gen2) = 8
    assert out.response_length == 8
    assert out.loss_mask == [1, 1, 0, 0, 0, 1, 1, 1]
    # turn1 score: 0.5 * 1.0 = 0.5; tool: 0.0; turn2 score: 0.5 * (1.0 - 0.4) = 0.3
    expected_offsets = [0.5, 0.5, 0.0, 0.0, 0.0, 0.3, 0.3, 0.3]
    assert out.turn_advantage_offsets is not None
    assert np.allclose(out.turn_advantage_offsets, expected_offsets, atol=1e-6)


def test_rollout_id_temperature_schedule_plumbing_and_zero_kl_score_centering(monkeypatch):
    """End-to-end test:
    rollout_id=10 -> AvaCoreRollout computes T_eff=0.8 (while args.rollout_temperature=1.05)
    -> Sample.sampling_temperature=0.8 -> convert_samples_to_train_data['rollout_temperatures']=[0.8, 0.8]
    -> score_centering_loss_function & chunked_lm_head produce exact 0 state_kl and 1.0 importance weight!
    """
    torch.manual_seed(123)
    vocab_size = 24
    hidden_dim = 8
    top_k = 4
    t_static = 1.05
    t_annealed = 0.8

    args = _base_rollout_args(
        rollout_temperature=t_static,
        rollout_temperature_end=t_annealed,
        rollout_temperature_schedule="linear",
        rollout_temperature_decay_start_step=0,
        rollout_temperature_decay_end_step=10,
        rollout_top_logprobs_num=top_k,
        rollout_sampling_logprobs_mode="selected",
        loss_type="score_centering",
        qkv_format="thd",
        allgather_cp=False,
        use_kl_loss=False,
        entropy_coef=0.0,
        observe_training_entropy=True,
        use_sampling_support_replay=False,
        vocab_size=vocab_size,
        log_probs_chunk_size=128,
        score_centering_is="tis",
        score_centering_tis_clip=2.0,
        score_centering_mis_low=0.5,
        score_centering_mis_high=5.0,
        score_centering_state_kl_mask_threshold=None,
        calculate_per_token_loss=False,
        lm_head_chunk_size=3,
        true_on_policy_mode=False,
        debug_unified_grad_fused_logprob=False,
    )

    hidden_weight = torch.randn(vocab_size, hidden_dim, dtype=torch.float32)
    # Build two trajectories (prompt=2 tokens, response=4 tokens -> total_length=6)
    sample_specs = [
        ([3, 4, 5, 6, 7, 8], 1.0),
        ([3, 4, 9, 10, 11, 12], 0.0),
    ]
    sample_hiddens: dict[int, torch.Tensor] = {}
    for idx, (toks, _) in enumerate(sample_specs):
        sample_hiddens[idx] = torch.randn(len(toks), hidden_dim, dtype=torch.float32)

    tok = _DummyTokenizer()
    captured_calls: list[dict] = []

    async def _fake_generate_fn(row, *, sampling_params, **replay):
        idx = int(row.key)
        captured_calls.append({"sampling_params": dict(sampling_params), "replay": dict(replay)})
        eff_t = float(sampling_params["temperature"])
        toks, _ = sample_specs[idx]
        prompt_toks = tuple(toks[:2])
        resp_toks = tuple(toks[2:])
        # Positions predicting resp_toks in sequence [p0, p1, r0, r1, r2, r3] are indices 1..4
        pred_hidden = sample_hiddens[idx][1:5]
        raw_logits = pred_hidden @ hidden_weight.t()
        scaled_log_probs = torch.log_softmax(raw_logits / eff_t, dim=-1)

        chosen_lps = tuple(
            float(scaled_log_probs[pos, tok_id].item()) for pos, tok_id in enumerate(resp_toks)
        )
        topk_vals, topk_ids = torch.topk(scaled_log_probs, k=top_k, dim=-1)

        root = Trace(message=ChatMessage(role="user", content=f"q{idx}"))
        seg_p = ChatSegment(tokens=prompt_toks, is_generated=False, tokenizer=tok)
        seg_r = ChatSegment(tokens=resp_toks, _log_probs=chosen_lps, is_generated=True, tokenizer=tok)
        tip = Trace(
            prev=root,
            message=ChatMessage(
                role="assistant",
                content=f"a{idx}",
                metadata={
                    "finish_reason": {"type": "stop"},
                    "weight_version": "10",
                    "sampler_logprobs": dict(replay["sampler_logprobs"]),
                    "output_top_logprobs": _encode_binary_top_logprobs(
                        topk_ids.numpy().astype(np.int32),
                        topk_vals.numpy().astype(np.float32),
                    ),
                },
            ),
            generated=True,
            segments=(seg_p, seg_r),
        )
        return (tip,)

    class _FakeRewardFn:
        async def evaluate(self, traces, row):
            idx = int(row.key)
            return Reward(score=sample_specs[idx][1], reason="exact")

    rollout = AvaCoreRollout.__new__(AvaCoreRollout)
    rollout.args = args
    rollout.grouped = False
    rollout.infra_timeout = 30.0
    rollout.infra_attempts = 1
    rollout.generate_fn = _fake_generate_fn
    rollout.reward_fn = _FakeRewardFn()
    rollout._verifier_timeout_as_failure = False
    rollout.turn_reward_cfg = None
    rollout.turn_reward = False
    rollout.recording = None
    rollout._monitor_dir = None
    rollout._latest_weight_version = None

    state = SimpleNamespace(
        args=args,
        aborted=False,
        generate_fn_semaphore=asyncio.Semaphore(4),
        generate_function=avacore_generate_fn,
        avacore=rollout,
        sampling_params={"temperature": t_static, "top_p": 1.0, "top_k": -1},
    )

    group_in = [
        Sample(index=0, group_index=0, epoch=0, prompt="q0"),
        Sample(index=1, group_index=0, epoch=0, prompt="q1"),
    ]
    # Drive through generate_and_rm_group with explicit rollout_id=10
    raw_group_out = asyncio.run(
        generate_and_rm_group(
            state,
            group_in,
            sampling_params={"temperature": t_static, "top_p": 1.0, "top_k": -1},
            evaluation=False,
            rollout_id=10,
        )
    )
    flat_samples = [s for item in raw_group_out for s in (item if isinstance(item, list) else [item])]
    assert len(flat_samples) == 2
    for call in captured_calls:
        assert call["sampling_params"]["temperature"] == pytest.approx(t_annealed)
        assert call["replay"]["sampler_logprobs"]["temperature"] == pytest.approx(t_annealed)
    for s in flat_samples:
        assert s.sampling_temperature == pytest.approx(t_annealed)
        # Convert Reward object to scalar float as Miles RM/get_reward_value expects when reward_key is None
        if isinstance(s.reward, Reward):
            s.reward = float(s.reward.score)

    # Also verify FullyAsyncRolloutFn._current_step_id resolves published weight_version as step index
    async_fn = FullyAsyncRolloutFn.__new__(FullyAsyncRolloutFn)
    async_fn.args = args
    async_fn._published_versions = {None: 10}
    async_fn._last_train_rollout_id = 3
    async_fn._output = None
    assert async_fn._current_step_id(group_in) == 10

    # Convert samples to train_data and verify rollout_temperatures is serialized
    train_data = convert_samples_to_train_data(
        args,
        flat_samples,
        metadata={},
        custom_convert_samples_to_train_data_func=None,
        custom_reward_post_process_func=None,
    )
    assert "rollout_temperatures" in train_data
    assert np.allclose(train_data["rollout_temperatures"], [t_annealed, t_annealed])

    # Run BOTH direct score_centering_loss_function AND chunked_lm_head with the same raw logits
    with _single_rank_dist_and_parallel(monkeypatch):
        unconcat_tokens = [torch.tensor(t, dtype=torch.long) for t in train_data["tokens"]]
        total_lengths = [len(t) for t in train_data["tokens"]]
        response_lengths = list(train_data["response_lengths"])
        loss_masks = [torch.tensor(m, dtype=torch.int32) for m in train_data["loss_masks"]]
        rollout_lps = [torch.tensor(lp, dtype=torch.float32) for lp in train_data["rollout_log_probs"]]
        advantages = [
            torch.full((resp_len,), float(rew), dtype=torch.float32)
            for resp_len, rew in zip(response_lengths, train_data["rewards"], strict=True)
        ]

        packed_hidden = torch.cat([sample_hiddens[0], sample_hiddens[1]], dim=0).unsqueeze(0)
        full_logits = packed_hidden @ hidden_weight.t()

        base_batch = {
            "unconcat_tokens": unconcat_tokens,
            "total_lengths": total_lengths,
            "response_lengths": response_lengths,
            "loss_masks": loss_masks,
            "rollout_log_probs": rollout_lps,
            "advantages": advantages,
            "rollout_topk_token_ids": train_data["rollout_topk_token_ids"],
            "rollout_topk_log_probs": train_data["rollout_topk_log_probs"],
            "rollout_temperatures": train_data["rollout_temperatures"],
        }
        reducer = get_sum_of_sample_mean(
            total_lengths,
            response_lengths,
            loss_masks,
            calculate_per_token_loss=False,
            qkv_format="thd",
        )

        # 1) Unchunked score_centering_loss_function with batch["rollout_temperatures"] = [0.8, 0.8]
        loss_direct, log_direct = score_centering_loss_function(args, dict(base_batch), full_logits, reducer)
        assert float(log_direct["sc_state_kl"].item()) == pytest.approx(0.0, abs=1e-6)
        assert float(log_direct["train_rollout_kl"].item()) == pytest.approx(0.0, abs=1e-6)
        assert float(log_direct["train_rollout_logprob_abs_diff"].item()) == pytest.approx(0.0, abs=1e-6)
        # sum_of_sample_mean sums per-sample means across the 2 samples -> 1.0 + 1.0 = 2.0
        assert float(log_direct["sc_importance_weight"].item()) == pytest.approx(2.0, abs=1e-6)

        # 2) Chunked LM head path with batch["rollout_temperatures"] = [0.8, 0.8]
        h_chunked = packed_hidden.transpose(0, 1).detach().clone().requires_grad_(True)
        w_chunked = hidden_weight.detach().clone().requires_grad_(True)
        chunked_batch = dict(base_batch)
        anchor = chunked_train_output_processor(
            hidden_states=h_chunked,
            output_layer=None,
            output_weight=w_chunked,
            context={"args": args, "batch": chunked_batch, "fp32_output": True},
            scale_logits=lambda z: z,
        )
        loss_chunked, log_chunked = score_centering_loss_function(args, chunked_batch, anchor, reducer)
        assert float(loss_chunked.item()) == pytest.approx(float(loss_direct.item()), rel=1e-5, abs=1e-5)
        assert float(log_chunked["sc_state_kl"].item()) == pytest.approx(0.0, abs=1e-5)
        assert float(log_chunked["train_rollout_kl"].item()) == pytest.approx(0.0, abs=1e-5)

        # 3) Control check: without rollout_temperatures, static args.rollout_temperature=1.05 != 0.8 produces non-zero KL!
        mismatched_batch = {k: v for k, v in base_batch.items() if k != "rollout_temperatures"}
        _, log_mismatch = score_centering_loss_function(args, mismatched_batch, full_logits, reducer)
        assert float(log_mismatch["sc_state_kl"].item()) > 1e-3


def test_multiturn_inline_indexer_topk_assembly_and_validation():
    tok = _DummyTokenizer()
    # 3 generated turns + trailing ungenerated tool tokens:
    # prompt: 4 tokens [0..4)
    # gen1:   3 tokens [4..7)   -> turn1 captures rows [0..6) (start_len=0, rows=6)
    # tool1:  2 tokens [7..9)
    # gen2:   3 tokens [9..12)  -> turn2 captures rows [6..11) (start_len=6, rows=5)
    # tool2:  2 tokens [12..14)
    # gen3:   2 tokens [14..16) -> turn3 captures rows [11..15) (start_len=11, rows=4)
    # trailing_tool: 3 tokens [16..19) -> ungenerated tail rows [15..18) padded with -1!
    num_idx_layers = 2
    topk = 4
    row_w = num_idx_layers * topk

    t1_arr = np.arange(0, 6 * row_w, dtype=np.int32)
    t2_arr = np.arange(100, 100 + 5 * row_w, dtype=np.int32)
    t3_arr = np.arange(200, 200 + 4 * row_w, dtype=np.int32)

    seg_p = ChatSegment(tokens=(1, 2, 3, 4), is_generated=False, tokenizer=tok)
    seg_g1 = ChatSegment(
        tokens=(5, 6, 7),
        _log_probs=(-0.1, -0.1, -0.1),
        is_generated=True,
        tokenizer=tok,
        metadata={
            "indexer_topk": t1_arr.tobytes(),
            "indexer_topk_start_len": 0,
            "indexer_topk_rows": 6,
        },
    )
    seg_u1 = ChatSegment(tokens=(8, 9), is_generated=False, tokenizer=tok)
    seg_g2 = ChatSegment(
        tokens=(10, 11, 12),
        _log_probs=(-0.1, -0.1, -0.1),
        is_generated=True,
        tokenizer=tok,
        metadata={
            "indexer_topk": t2_arr.tobytes(),
            "indexer_topk_start_len": 6,
            "indexer_topk_rows": 5,
        },
    )
    seg_u2 = ChatSegment(tokens=(13, 14), is_generated=False, tokenizer=tok)
    seg_g3 = ChatSegment(
        tokens=(15, 16),
        _log_probs=(-0.1, -0.1),
        is_generated=True,
        tokenizer=tok,
        metadata={
            "indexer_topk": t3_arr.tobytes(),
            "indexer_topk_start_len": 11,
            "indexer_topk_rows": 4,
        },
    )
    seg_tail = ChatSegment(tokens=(17, 18, 19), is_generated=False, tokenizer=tok)

    # Exercise string csa_compress_ratios via ast.literal_eval AND inferred topk (dsa_indexer_topk=None)
    args = _base_rollout_args(
        use_rollout_indexer_replay=True,
        dsa_indexer_topk=None,
        csa_compress_ratios="[1, 4, 1, 4]",
    )
    segments_with_tail = [seg_p, seg_g1, seg_u1, seg_g2, seg_u2, seg_g3, seg_tail]
    total_len = sum(len(s.tokens) for s in segments_with_tail)
    assert total_len == 19

    assembled = _assemble_inline_indexer_topk(args, segments_with_tail, total_len)
    assert assembled.shape == (18, num_idx_layers, topk)
    expected_captured = np.concatenate([t1_arr, t2_arr, t3_arr]).reshape(15, num_idx_layers, topk)
    assert np.array_equal(assembled[:15], expected_captured)
    assert np.all(assembled[15:] == -1)

    # Error case 1: generated turn missing indexer_topk
    seg_g2_missing = ChatSegment(
        tokens=(10, 11, 12),
        _log_probs=(-0.1, -0.1, -0.1),
        is_generated=True,
        tokenizer=tok,
        metadata={},
    )
    with pytest.raises(ValueError, match="generated segments lack 'indexer_topk'"):
        _assemble_inline_indexer_topk(
            args,
            [seg_p, seg_g1, seg_u1, seg_g2_missing, seg_u2, seg_g3],
            16,
        )

    # Error case 2: truncated / mismatched buffer size
    seg_g3_bad_size = ChatSegment(
        tokens=(15, 16),
        _log_probs=(-0.1, -0.1),
        is_generated=True,
        tokenizer=tok,
        metadata={
            "indexer_topk": t3_arr[:-row_w].tobytes(),  # 3 rows instead of 4 -> total 14 != 15
            "indexer_topk_start_len": 11,
            "indexer_topk_rows": 3,
        },
    )
    with pytest.raises(ValueError, match="do not match captured"):
        _assemble_inline_indexer_topk(
            args,
            [seg_p, seg_g1, seg_u1, seg_g2, seg_u2, seg_g3_bad_size],
            16,
        )


def test_async_data_buffer_persist_group_materializes_spool_and_router_post_no_readerror_retry(tmp_path):
    # 1) DefaultDataBuffer._persist_group safely materializes all 4 spooled fields into group_*.pt
    cache_dir = tmp_path / "async_cache"
    spool_dir = tmp_path / "spool"
    args = _base_rollout_args(
        async_data_buffer_capacity_factor=2.0,
        rollout_batch_size=2,
        async_data_buffer_sampling_mode="fifo",
        dynamic_sampling_filter_path=None,
        max_weight_staleness=None,
        use_miles_dashboard=False,
        rollout_monitor_dir=None,
        async_data_buffer_cache_dir=str(cache_dir),
    )

    r3_expected = np.arange(5 * 2 * 2, dtype=np.int32).reshape(5, 2, 2)
    sc_ids_expected = np.array([[1, 2], [3, 4], [5, -1], [2, 3]], dtype=np.int32)
    sc_lps_expected = np.array([[-0.1, -0.5], [-0.2, -0.9], [-0.05, -np.inf], [-0.3, -0.4]], dtype=np.float32)
    sm_expected = RolloutSamplingMask.from_mask_list([[1, 2], [3, 4], [5], [2, 3]])

    prompt_s = Sample(index=7, group_index=3, prompt="hello")
    fin_s = Sample(
        index=7,
        group_index=3,
        prompt="hello",
        tokens=[10, 11, 20, 21, 22, 23],
        response="ans",
        response_length=4,
        reward=1.0,
        status=Sample.Status.COMPLETED,
        rollout_log_probs=[-0.1, -0.2, -0.05, -0.3],
        sampling_temperature=0.8,
        rollout_routed_experts=r3_expected.copy(),
        rollout_topk_token_ids=sc_ids_expected.copy(),
        rollout_topk_log_probs=sc_lps_expected.copy(),
        rollout_sampling_mask=sm_expected,
    )
    assert spool_sample_replay_inplace(fin_s, spool_dir=spool_dir)
    assert fin_s.rollout_replay_spool is not None
    assert fin_s.rollout_sampling_mask is None

    buf1 = DefaultDataBuffer(DataBufferConstructorInput(args=args, unused_handler_fn=lambda _: None))
    asyncio.run(buf1.put(DataBufferInput(prompt_group=[prompt_s], group=[fin_s])))

    # In-memory queued sample keeps its low-RAM spool handle until consumed or cleaned up
    assert fin_s.rollout_replay_spool is not None
    # Simulate process exit / GC deleting the transient .spool file!
    cleanup_samples_replay_spool([fin_s])

    # Reload from disk cache in a fresh DefaultDataBuffer and verify all 4 fields + sampling_temperature survived!
    buf2 = DefaultDataBuffer(DataBufferConstructorInput(args=args, unused_handler_fn=lambda _: None))
    restored_entry = asyncio.run(buf2.get())
    rs = restored_entry.group[0]
    assert rs.rollout_replay_spool is None
    assert rs.sampling_temperature == pytest.approx(0.8)
    assert np.array_equal(rs.rollout_routed_experts, r3_expected)
    assert np.array_equal(rs.rollout_topk_token_ids, sc_ids_expected)
    assert np.allclose(
        np.where(np.isfinite(rs.rollout_topk_log_probs), rs.rollout_topk_log_probs, -999.0),
        np.where(np.isfinite(sc_lps_expected), sc_lps_expected, -999.0),
    )
    assert rs.rollout_sampling_mask is not None
    rs_ids, rs_offsets = rs.rollout_sampling_mask._as_tensors()
    assert rs_ids.tolist() == [1, 2, 3, 4, 5, 2, 3]
    assert rs_offsets.tolist() == [0, 2, 4, 5, 7]

    # 1b) generate_and_rm_group incremental debug dump runs off-thread without blocking event loop
    debug_tpl = str(tmp_path / "debug_dumps" / "rollout_{rollout_id}.pt")
    dbg_args = _base_rollout_args(save_debug_rollout_data=debug_tpl)

    async def _fast_gen(inp):
        from miles.rollout.base_types import GenerateFnOutput

        out_s = Sample(
            index=inp.sample.index,
            group_index=inp.sample.group_index,
            prompt=inp.sample.prompt,
            tokens=[1, 2, 3],
            response="ok",
            response_length=2,
            reward=1.0 if inp.sample.index == 0 else 0.0,
            status=Sample.Status.COMPLETED,
        )
        return GenerateFnOutput(samples=out_s)

    dbg_state = SimpleNamespace(
        args=dbg_args,
        aborted=False,
        generate_fn_semaphore=asyncio.Semaphore(4),
        generate_function=_fast_gen,
        avacore=None,
    )
    dbg_group = [
        Sample(index=0, group_index=99, prompt="p"),
        Sample(index=1, group_index=99, prompt="p"),
    ]
    asyncio.run(generate_and_rm_group(dbg_state, dbg_group, {"temperature": 1.0}, evaluation=False, rollout_id=1))
    saved_prompt_pt = tmp_path / "debug_dumps" / "partial_groups" / "by_prompt" / "prompt_99.pt"
    assert saved_prompt_pt.is_file()

    # 2) MilesRouter does NOT retry POST on httpx.ReadError, DOES retry POST on httpx.ConnectError,
    #    and DOES retry GET on httpx.ReadError
    router = MilesRouter.__new__(MilesRouter)
    router.worker_request_counts = {"http://127.0.0.1:19999": 0}
    router.worker_failure_counts = {"http://127.0.0.1:19999": 0}
    router.worker_pinned_counts = {"http://127.0.0.1:19999": 0}
    router.dead_workers = set()
    router.consistent_hashing = False
    router.max_connections = 16
    router.timeout = 5.0
    router.verbose = False
    router._extract_routing_key = lambda headers: None
    router._use_url = lambda routing_key=None: "http://127.0.0.1:19999"
    router._finish_url = lambda url: None

    class _DummyReq:
        def __init__(self, method: str, payload: bytes = b'{"text":"hi"}'):
            self.method = method
            self.headers = {"content-type": "application/json"}
            self._payload = payload

        async def body(self) -> bytes:
            return self._payload

    class _DummyResp:
        def __init__(self, payload: bytes = b'{"ok":true}', status_code: int = 200):
            self._payload = payload
            self.status_code = status_code
            self.headers = {"content-type": "application/json"}

        async def aread(self) -> bytes:
            return self._payload

    # POST + ReadError -> 1 attempt ONLY, returns 502 immediately
    post_read_err_mock = AsyncMock(side_effect=httpx.ReadError("socket dropped mid-generation"))
    router.client = SimpleNamespace(request=post_read_err_mock)
    res_post_read = asyncio.run(router.do_proxy(_DummyReq("POST"), "generate"))
    assert post_read_err_mock.await_count == 1
    assert res_post_read["status_code"] == 502

    # POST + ConnectError -> retried (fails twice, succeeds on 3rd attempt)
    post_conn_mock = AsyncMock(
        side_effect=[
            httpx.ConnectError("refused 1"),
            httpx.ConnectError("refused 2"),
            _DummyResp(),
        ]
    )
    router.client = SimpleNamespace(request=post_conn_mock)
    res_post_conn = asyncio.run(router.do_proxy(_DummyReq("POST"), "generate"))
    assert post_conn_mock.await_count == 3
    assert res_post_conn["status_code"] == 200

    # GET + ReadError -> retried (idempotent!)
    get_read_mock = AsyncMock(
        side_effect=[
            httpx.ReadError("reset on health check"),
            _DummyResp(),
        ]
    )
    router.client = SimpleNamespace(request=get_read_mock)
    res_get_read = asyncio.run(router.do_proxy(_DummyReq("GET", b""), "health"))
    assert get_read_mock.await_count == 2
    assert res_get_read["status_code"] == 200


def test_gar_redistribution_and_turn_credit_rollout_id_annealing(monkeypatch):
    # 1) GAR redistribution in convert_samples_to_train_data
    args = _base_rollout_args(
        use_gar_redistribution=True,
        gar_factor_min=0.25,
        gar_factor_max=2.0,
        gar_max_scale_lambda=None,
        n_samples_per_prompt=3,
    )
    samples = [
        Sample(
            index=0,
            group_index=0,
            tokens=[1, 2, 3],
            response="a",
            response_length=2,
            reward=1.0,
            status=Sample.Status.COMPLETED,
            metadata={"gar_quality_factor": 1.5},
        ),
        Sample(
            index=1,
            group_index=0,
            tokens=[1, 2, 4],
            response="b",
            response_length=2,
            reward=1.0,
            status=Sample.Status.COMPLETED,
            metadata={"gar_quality_factor": 0.5},
        ),
        Sample(
            index=2,
            group_index=0,
            tokens=[1, 2, 5],
            response="c",
            response_length=2,
            reward=0.0,
            status=Sample.Status.COMPLETED,
            metadata={},
        ),
    ]
    td = convert_samples_to_train_data(args, samples, {}, None, None)
    # High-quality positive sample gets strictly larger positive advantage than low-quality positive sample,
    # while preserving total sum of group advantages (0.0)!
    assert td["rewards"][0] > td["rewards"][1] > 0.0
    assert td["rewards"][2] < 0.0
    assert sum(td["rewards"]) == pytest.approx(0.0, abs=1e-5)

    # 2) rollout_id annealing in compute_advantages_and_returns
    with _single_rank_dist_and_parallel(monkeypatch):
        adv_args = Namespace(
            advantage_estimator="grpo",
            skip_actor_forward_only=False,
            use_rollout_logprobs=True,
            kl_coef=0.0,
            kl_loss_type="low_var_kl",
            use_opd=False,
            normalize_advantages=False,
            qkv_format="thd",
            turn_reward_mode="additive",
            turn_reward_length_norm="none",
            turn_reward_length_ref=256.0,
            turn_reward_center=False,
            turn_reward_l1_cap=None,
            turn_reward_anneal_start_step=0,
            turn_reward_anneal_end_step=10,
        )
        rd = {
            "rollout_log_probs": [torch.tensor([-0.1, -0.2], dtype=torch.float32)],
            "rewards": [1.0],
            "response_lengths": [2],
            "loss_masks": [torch.tensor([1, 1], dtype=torch.int32)],
            "total_lengths": [4],
            "turn_advantage_weights": [torch.tensor([0.4, -0.2], dtype=torch.float32)],
        }
        compute_advantages_and_returns(adv_args, rd, rollout_id=5)
        # At step 5 of [0, 10], anneal_scale = 0.5 -> additive turn credit = 1.0 + 0.5 * [0.4, -0.2] = [1.2, 0.9]
        assert torch.allclose(rd["advantages"][0], torch.tensor([1.2, 0.9], dtype=torch.float32), atol=1e-6)
