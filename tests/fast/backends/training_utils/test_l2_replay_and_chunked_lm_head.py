from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from miles.backends.training_utils.loss.hub.chunked_lm_head import (
    chunked_forward_only_output_processor,
    chunked_train_output_processor,
    consume_chunked_lm_head_cache,
)
from miles.backends.training_utils.loss.hub.logit_processors import get_log_probs_and_entropy
from miles.backends.training_utils.loss.hub.score_centering_loss import _candidate_log_probs
from miles.utils.replay_base import Replay
from miles.utils.rollout_topk_logprobs import SparseTopkCandidates
from miles.utils.sample_replay_spool import spool_sample_replay_inplace
from miles.utils.sampling_mask import RolloutSamplingMask
from miles.utils.types import Sample


@dataclass(frozen=True)
class _DummyGroup:
    size: int = 1
    rank: int = 0
    group: object = None


@dataclass(frozen=True)
class _DummyParallelState:
    tp: _DummyGroup = _DummyGroup()
    cp: _DummyGroup = _DummyGroup()


def test_standalone_l2_imports_and_lm_head_chunk_size_arg():
    # Must import cleanly on standalone PR-L2 without PR-L3 modules (e.g. gar.py)
    import miles.ray.rollout.train_data_conversion as tdc
    from miles.utils.arguments import get_miles_extra_args_provider

    assert hasattr(tdc, "convert_samples_to_train_data")
    parser = ArgumentParser()
    get_miles_extra_args_provider()(parser)
    parsed, _ = parser.parse_known_args(["--lm-head-chunk-size", "2048", "--skip-weight-checksum"])
    assert parsed.lm_head_chunk_size == 2048
    assert parsed.skip_weight_checksum is True


def test_replay_record_lazy_0arg_and_1arg_direction_with_reset_hook():
    replay = Replay(stream_idx=0)
    reset_calls: list[str] = []
    directions_seen: list[str] = []

    t0 = torch.tensor([[1, 2]], dtype=torch.int32)
    t_fwd = torch.tensor([[3, 4]], dtype=torch.int32)
    t_bwd = torch.tensor([[5, 6]], dtype=torch.int32)

    # 0-arg loader (including closure default arg pattern)
    replay.record_lazy(lambda _t=t0: _t, reset_hook=lambda: reset_calls.append("h0"))
    # 1-arg direction loader (matching indexer_store.py)
    replay.record_lazy(
        lambda direction, _f=t_fwd, _b=t_bwd: (directions_seen.append(direction), _f if direction == "forward" else _b)[1],
        reset_hook=lambda: reset_calls.append("h1"),
    )

    assert torch.equal(replay.pop_forward(), t0)
    assert torch.equal(replay.pop_forward(), t_fwd)
    assert directions_seen == ["forward"]

    replay.clear_forward()
    assert replay.forward_index == 0
    assert reset_calls == ["h0", "h1"]

    assert torch.equal(replay.pop_backward(), t0)
    assert torch.equal(replay.pop_backward(), t_bwd)
    assert directions_seen == ["forward", "backward"]

    replay.rewind()
    assert replay.forward_index == 0 and replay.backward_index == 0
    assert reset_calls == ["h0", "h1", "h0", "h1"]

    replay.clear()
    assert reset_calls == ["h0", "h1", "h0", "h1", "h0", "h1"]
    assert replay.reset_hooks == []
    assert replay.top_indices_list == []


def test_sample_spool_4_field_restoration_and_strip_last_output_tokens(tmp_path):
    class _DummyTokenizer:
        def decode(self, token_ids):
            return ",".join(map(str, token_ids))

    # Prompt len 2 + response len 4 = 6 tokens -> 5 routed/indexer rows
    r3 = np.arange(5 * 2 * 2, dtype=np.uint8).reshape(5, 2, 2)
    sc_ids = SparseTopkCandidates(
        length=4,
        width=2,
        fill_value=-1,
        row_map=np.array([0, 1, 2, 3], dtype=np.int32),
        values=np.array([[10, 11], [12, 13], [14, 15], [16, 17]], dtype=np.int32),
    )
    sc_lps = SparseTopkCandidates(
        length=4,
        width=2,
        fill_value=-np.inf,
        row_map=np.array([0, 1, 2, 3], dtype=np.int32),
        values=np.array([[-0.5, -1.0], [-0.4, -1.1], [-0.3, -1.2], [-0.2, -1.3]], dtype=np.float32),
    )
    sm = RolloutSamplingMask(
        ids=torch.tensor([10, 11, 12, 13, 14, 15, 16, 17], dtype=torch.int32),
        offsets=torch.tensor([0, 2, 4, 6, 8], dtype=torch.int64),
    )

    sample = Sample(
        index=1,
        tokens=[100, 101, 201, 202, 203, 204],
        response_length=4,
        loss_mask=[1, 1, 1, 1],
        rollout_log_probs=[-0.5, -0.4, -0.3, -0.2],
        rollout_routed_experts=r3,
        rollout_topk_token_ids=sc_ids,
        rollout_topk_log_probs=sc_lps,
        rollout_sampling_mask=sm,
        rollout_indexer_refs=[
            {"start": 0, "rows": 3},
            {"start": 3, "rows": 2},
        ],
    )
    assert spool_sample_replay_inplace(sample, spool_dir=tmp_path)
    assert sample.rollout_replay_spool is not None
    assert sample.rollout_sampling_mask is None

    # 1. Sample.to_dict() preserves all 4 fields including RolloutSamplingMask without unlinking spool
    d = sample.to_dict()
    assert "rollout_replay_spool" not in d
    assert d["rollout_sampling_mask"] is not None
    assert len(d["rollout_sampling_mask"]) == 4
    assert np.array_equal(d["rollout_routed_experts"], r3)
    assert d["rollout_topk_token_ids"].shape == (4, 2)
    restored = Sample.from_dict(d)
    restored.validate()
    assert restored.rollout_sampling_mask is not None and len(restored.rollout_sampling_mask) == 4

    # 2. strip_last_output_tokens(1) preserves prefix RolloutSamplingMask AND slices rollout_indexer_refs visible count
    with patch("miles.utils.sample_replay_spool.resolve_sample_replay_spool_dir", return_value=tmp_path):
        sample.strip_last_output_tokens(1, _DummyTokenizer())
    assert sample.response_length == 3
    assert len(sample.tokens) == 5
    assert sample.rollout_indexer_refs == [
        {"start": 0, "rows": 3, "visible": 3},
        {"start": 3, "rows": 2, "visible": 1},
    ]
    d_after = sample.to_dict()
    assert d_after["rollout_sampling_mask"] is not None
    assert len(d_after["rollout_sampling_mask"]) == 3
    assert d_after["rollout_routed_experts"].shape == (4, 2, 2)
    assert d_after["rollout_topk_token_ids"].shape == (3, 2)
    sample.rollout_replay_spool.unlink()


@pytest.mark.parametrize("loss_type", ["policy_loss", "score_centering"])
def test_chunked_lm_head_per_sample_temperatures_exact_forward_and_backward(loss_type: str):
    created_pg = False
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
        created_pg = True
    try:
        _run_chunked_lm_head_temp_check(loss_type)
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def _run_chunked_lm_head_temp_check(loss_type: str):
    torch.manual_seed(123)
    vocab_size = 37
    hidden_size = 16
    # Two packed THD samples: sample 0 (prompt 2, resp 5, T=0.8), sample 1 (prompt 3, resp 4, T=1.2)
    tok0 = torch.randint(0, vocab_size, (7,), dtype=torch.long)
    tok1 = torch.randint(0, vocab_size, (7,), dtype=torch.long)
    total_lengths = [7, 7]
    response_lengths = [5, 4]
    total_t = sum(total_lengths)
    rollout_temperatures = [0.8, 1.2]

    args = Namespace(
        lm_head_chunk_size=2,
        log_probs_chunk_size=-1,
        qkv_format="thd",
        allgather_cp=False,
        loss_type=loss_type,
        rollout_temperature=1.05,  # static fallback differs from both 0.8 and 1.2!
        entropy_coef=0.02,
        observe_training_entropy=True,
        use_kl_loss=True,
        use_sampling_support_replay=False,
        true_on_policy_mode=False,
        vocab_size=vocab_size,
        debug_unified_grad_fused_logprob=False,
    )

    cand0 = torch.randint(0, vocab_size, (5, 3), dtype=torch.long)
    cand1 = torch.randint(0, vocab_size, (4, 3), dtype=torch.long)

    # Chunked run
    hidden_sbh = torch.randn(total_t, 1, hidden_size, dtype=torch.float32, requires_grad=True)
    lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
    batch_chunked = {
        "unconcat_tokens": [tok0, tok1],
        "total_lengths": total_lengths,
        "response_lengths": response_lengths,
        "rollout_temperatures": rollout_temperatures,
        "rollout_topk_token_ids": [cand0, cand1],
    }

    dummy_ps = _DummyParallelState(
        tp=_DummyGroup(size=1, rank=0, group=dist.group.WORLD),
        cp=_DummyGroup(size=1, rank=0, group=dist.group.WORLD),
    )
    with (
        patch("miles.backends.training_utils.loss.hub.chunked_lm_head.get_parallel_state", return_value=dummy_ps),
        patch("miles.backends.training_utils.loss.hub.logit_processors.get_parallel_state", return_value=dummy_ps),
        patch("miles.backends.training_utils.loss.hub.score_centering_loss.get_parallel_state", return_value=dummy_ps),
    ):
        anchor = chunked_train_output_processor(
            hidden_states=hidden_sbh,
            output_layer=lm_head,
            output_weight=None,
            context={"args": args, "batch": batch_chunked, "fp32_output": True},
            scale_logits=lambda z: z,
        )
        cached = consume_chunked_lm_head_cache(batch_chunked)
        assert cached is not None

        if loss_type == "policy_loss":
            g0 = torch.randn_like(cached["log_probs"][0])
            g1 = torch.randn_like(cached["log_probs"][1])
            ge0 = torch.randn_like(cached["entropy"][0])
            ge1 = torch.randn_like(cached["entropy"][1])
            loss_chunked = (
                (cached["log_probs"][0] * g0).sum()
                + (cached["log_probs"][1] * g1).sum()
                + (cached["entropy"][0] * ge0).sum()
                + (cached["entropy"][1] * ge1).sum()
                + 0.0 * anchor.sum()
            )
        else:
            g0 = torch.randn_like(cached["selected"][0])
            g1 = torch.randn_like(cached["selected"][1])
            gk0 = torch.randn_like(cached["kl_log_probs"][0])
            gk1 = torch.randn_like(cached["kl_log_probs"][1])
            ge0 = torch.randn_like(cached["entropy"][0])
            ge1 = torch.randn_like(cached["entropy"][1])
            loss_chunked = (
                (cached["selected"][0] * g0).sum()
                + (cached["selected"][1] * g1).sum()
                + (cached["kl_log_probs"][0] * gk0).sum()
                + (cached["kl_log_probs"][1] * gk1).sum()
                + (cached["entropy"][0] * ge0).sum()
                + (cached["entropy"][1] * ge1).sum()
                + 0.0 * anchor.sum()
            )
        loss_chunked.backward()
        grad_h_chunked = hidden_sbh.grad.clone()
        grad_w_chunked = lm_head.weight.grad.clone()

        # Exact manual unchunked reference using logits / T_i per sample
        hidden_ref = hidden_sbh.detach().clone().requires_grad_(True)
        w_ref = lm_head.weight.detach().clone().requires_grad_(True)
        full_logits = torch.matmul(hidden_ref.transpose(0, 1), w_ref.t())  # [1, T, V]

        # Also verify unchunked loss helpers match manual logits / T_i reference
        if loss_type == "policy_loss":
            ref_out = get_log_probs_and_entropy(
                full_logits,
                args=args,
                unconcat_tokens=[tok0, tok1],
                total_lengths=total_lengths,
                response_lengths=response_lengths,
                with_entropy=True,
                entropy_requires_grad=True,
                rollout_temperatures=rollout_temperatures,
            )
            # Direct manual PyTorch log_softmax(z / T_i)
            z0 = full_logits[0, 1:6, :vocab_size] / 0.8
            z1 = full_logits[0, 9:13, :vocab_size] / 1.2
            lp0_manual = torch.log_softmax(z0, dim=-1).gather(-1, tok0[2:].unsqueeze(-1)).squeeze(-1)
            lp1_manual = torch.log_softmax(z1, dim=-1).gather(-1, tok1[3:].unsqueeze(-1)).squeeze(-1)
            assert torch.allclose(cached["log_probs"][0], lp0_manual, atol=1e-5, rtol=1e-5)
            assert torch.allclose(cached["log_probs"][1], lp1_manual, atol=1e-5, rtol=1e-5)
            assert torch.allclose(cached["log_probs"][0], ref_out["log_probs"][0], atol=1e-6, rtol=1e-6)
            assert torch.allclose(cached["log_probs"][1], ref_out["log_probs"][1], atol=1e-6, rtol=1e-6)
            assert torch.allclose(cached["entropy"][0], ref_out["entropy"][0], atol=1e-5, rtol=1e-5)
            assert torch.allclose(cached["entropy"][1], ref_out["entropy"][1], atol=1e-5, rtol=1e-5)

            loss_ref = (
                (ref_out["log_probs"][0] * g0).sum()
                + (ref_out["log_probs"][1] * g1).sum()
                + (ref_out["entropy"][0] * ge0).sum()
                + (ref_out["entropy"][1] * ge1).sum()
            )
        else:
            batch_ref = {
                "unconcat_tokens": [tok0, tok1],
                "total_lengths": total_lengths,
                "response_lengths": response_lengths,
                "rollout_temperatures": rollout_temperatures,
                "rollout_topk_token_ids": [cand0, cand1],
            }
            ref_out = _candidate_log_probs(args, batch_ref, full_logits)
            z0 = full_logits[0, 1:6, :vocab_size] / 0.8
            z1 = full_logits[0, 9:13, :vocab_size] / 1.2
            ids0 = torch.cat([tok0[2:].unsqueeze(-1), cand0], dim=-1)
            ids1 = torch.cat([tok1[3:].unsqueeze(-1), cand1], dim=-1)
            sel0_manual = torch.log_softmax(z0, dim=-1).gather(-1, ids0)
            sel1_manual = torch.log_softmax(z1, dim=-1).gather(-1, ids1)
            assert torch.allclose(cached["selected"][0], sel0_manual, atol=1e-5, rtol=1e-5)
            assert torch.allclose(cached["selected"][1], sel1_manual, atol=1e-5, rtol=1e-5)
            assert torch.allclose(cached["selected"][0], ref_out["selected"][0], atol=1e-6, rtol=1e-6)
            assert torch.allclose(cached["selected"][1], ref_out["selected"][1], atol=1e-6, rtol=1e-6)
            assert torch.allclose(cached["entropy"][0], ref_out["entropy"][0], atol=1e-5, rtol=1e-5)
            assert torch.allclose(cached["entropy"][1], ref_out["entropy"][1], atol=1e-5, rtol=1e-5)

            loss_ref = (
                (ref_out["selected"][0] * g0).sum()
                + (ref_out["selected"][1] * g1).sum()
                + (ref_out["kl_log_probs"][0] * gk0).sum()
                + (ref_out["kl_log_probs"][1] * gk1).sum()
                + (ref_out["entropy"][0] * ge0).sum()
                + (ref_out["entropy"][1] * ge1).sum()
            )

        loss_ref.backward()
        assert torch.allclose(grad_h_chunked, hidden_ref.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(grad_w_chunked, w_ref.grad, atol=1e-5, rtol=1e-5)

        # Also test chunked_forward_only_output_processor per-sample temperatures
        fwd_ctx = {
            "args": args,
            "unconcat_tokens": [tok0, tok1],
            "total_lengths": total_lengths,
            "response_lengths": response_lengths,
            "with_entropy": True,
            "max_seq_lens": None,
            "rollout_sampling_mask": None,
            "rollout_temperatures": rollout_temperatures,
            "fp32_output": True,
        }
        chunked_forward_only_output_processor(
            hidden_states=hidden_sbh.detach(),
            output_layer=lm_head,
            output_weight=None,
            context=fwd_ctx,
            scale_logits=lambda z: z,
        )
        fwd_res = fwd_ctx["result"]
        z0 = full_logits.detach()[0, 1:6, :vocab_size] / 0.8
        z1 = full_logits.detach()[0, 9:13, :vocab_size] / 1.2
        assert torch.allclose(
            fwd_res["log_probs"][0],
            torch.log_softmax(z0, dim=-1).gather(-1, tok0[2:].unsqueeze(-1)).squeeze(-1),
            atol=1e-5,
            rtol=1e-5,
        )
        assert torch.allclose(
            fwd_res["log_probs"][1],
            torch.log_softmax(z1, dim=-1).gather(-1, tok1[3:].unsqueeze(-1)).squeeze(-1),
            atol=1e-5,
            rtol=1e-5,
        )
