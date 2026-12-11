"""Chunked LM-head projection + logprob/entropy computation for GPTModel `output_processor`.

Under `TP=1` with large vocabularies (e.g. N266 `vocab_size=129280`) and long sequences
(`T=16384..32768`), materializing full `[1, T, V]` logits and their backward gradient tensor
consumes 17-34 GiB per GPU and projects prompt tokens whose logits are never used in RL loss.

By hooking into `GPTModel.forward(output_processor=...)`, we:
1. Keep `output_layer` inside `GPTModel.forward` so Megatron-FSDP unshards `output_layer.weight`
   exactly once in forward and once in backward with zero extra collectives.
2. Slice only response hidden states (`[R_i, H]`), skipping non-response prompt tokens completely.
3. Wrap all `lm_head_chunk_size` sub-chunks inside a single `torch.autograd.Function`
   (`_ChunkedLMHeadTrainFn`) during training so:
   - Full `[T, V]` logits / `grad_logits` are never materialized (`[2048, 129280]` = 0.5 GiB transient).
   - `output_layer.weight` accumulates across all response chunks into `main_grad` (or `grad_w`)
     before firing `Megatron-FSDP`'s `post_accumulate_grad_hook` **exactly once** per microbatch.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron.core.tensor_parallel.mappings import gather_from_tensor_model_parallel_region

from miles.backends.training_utils.data.context_parallel import allgather_cp_redistribute
from miles.backends.training_utils.data.sampling_mask import build_local_sampling_mask
from miles.backends.training_utils.loss.hub.logit_processors import _iter_response_chunks, get_log_probs_and_entropy
from miles.backends.training_utils.loss.hub.math_utils import calculate_log_probs_and_entropy
from miles.backends.training_utils.loss.hub.score_centering import selected_log_probs_and_entropy
from miles.backends.training_utils.loss.hub.score_centering_loss import _candidate_ids
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.sampling_mask import RolloutSamplingMask
from miles.utils.types import RolloutBatch

try:
    import fused_weight_gradient_mlp_cuda

    _HAVE_FUSED_WGRAD = True
except ImportError:
    _HAVE_FUSED_WGRAD = False

try:
    from transformer_engine.pytorch.module.base import get_dummy_wgrad

    _HAVE_TE_DUMMY_WGRAD = True
except ImportError:
    _HAVE_TE_DUMMY_WGRAD = False


CHUNKED_LM_HEAD_CACHE_KEY = "_chunked_lm_head_cache"


def consume_chunked_lm_head_cache(batch: RolloutBatch) -> dict[str, list[torch.Tensor]] | None:
    """Pop and return precomputed logprob/entropy tensors produced by ``chunked_train_output_processor``."""
    return batch.pop(CHUNKED_LM_HEAD_CACHE_KEY, None)


def should_use_chunked_lm_head_forward_only(
    args: Namespace,
    f: Callable[..., Any],
    *,
    is_pp_last_stage: bool,
) -> bool:
    return (
        getattr(args, "lm_head_chunk_size", -1) > 0
        and is_pp_last_stage
        and not getattr(args, "sequence_parallel", False)
        and f is get_log_probs_and_entropy
        and not getattr(args, "enable_mtp_training", False)
        and not getattr(args, "true_on_policy_mode", False)
    )


def should_use_chunked_lm_head_train(
    args: Namespace,
    batch: RolloutBatch,
    *,
    is_pp_last_stage: bool,
    return_schedule_plan: bool = False,
) -> bool:
    return (
        getattr(args, "lm_head_chunk_size", -1) > 0
        and is_pp_last_stage
        and not getattr(args, "sequence_parallel", False)
        and not return_schedule_plan
        and batch.get("loss_fn") is None
        and getattr(args, "loss_type", None) in ("score_centering", "policy_loss")
        and not getattr(args, "enable_mtp_training", False)
        and not getattr(args, "true_on_policy_mode", False)
    )


def _resolve_output_weight(output_layer: Any, output_weight: torch.Tensor | None) -> torch.Tensor:
    if output_weight is not None:
        return output_weight
    w = getattr(output_layer, "weight", None)
    if isinstance(w, torch.Tensor):
        return w
    return next(output_layer.parameters())


def _should_gather_tp_logits(output_layer: Any, runtime_gather_output: bool | None, tp_size: int) -> bool:
    if tp_size <= 1:
        return False
    if runtime_gather_output is not None:
        return bool(runtime_gather_output)
    return bool(getattr(output_layer, "gather_output", False))


def _project_rows_from_weight(
    h_rows: torch.Tensor,
    w_param: torch.Tensor,
    *,
    gather_tp: bool,
    tp_group: Any,
    scale_logits: Callable[[torch.Tensor], torch.Tensor],
    fp32_output: bool,
) -> torch.Tensor:
    raw_logits = F.linear(h_rows.to(w_param.dtype), w_param)
    if gather_tp:
        raw_logits = gather_from_tensor_model_parallel_region(raw_logits, group=tp_group)
    logits_cv = scale_logits(raw_logits)
    if fp32_output and logits_cv.dtype != torch.float32:
        logits_cv = logits_cv.float()
    return logits_cv


def _accumulate_wgrad_chunk(
    main_grad: torch.Tensor,
    h_sub_det: torch.Tensor,
    d_raw_logits: torch.Tensor,
) -> None:
    if _HAVE_FUSED_WGRAD and main_grad.is_cuda:
        if main_grad.dtype == torch.float32:
            fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(
                h_sub_det.contiguous(),
                d_raw_logits.contiguous(),
                main_grad,
            )
            return
        if main_grad.dtype in (torch.float16, torch.bfloat16):
            fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp16(
                h_sub_det.contiguous(),
                d_raw_logits.contiguous(),
                main_grad,
            )
            return
    main_grad.add_(d_raw_logits.float().t().matmul(h_sub_det.float()).to(main_grad.dtype))


def _eval_sc_from_logits(
    logits_sub: torch.Tensor,
    ids_sub: torch.Tensor,
    *,
    args: Namespace,
    tp_group: Any,
    with_entropy: bool,
    replay: bool,
    support_only: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    selected, entropy = selected_log_probs_and_entropy(
        logits_sub,
        ids_sub,
        group=tp_group,
        vocab_size=getattr(args, "vocab_size", None),
        temperature=args.rollout_temperature,
        chunk_size=args.log_probs_chunk_size,
        with_entropy=with_entropy and (not replay or support_only),
        sampling_support=support_only,
    )
    kl_lp = selected[:, 0] if args.use_kl_loss else selected.new_empty((0,))
    if replay and not support_only:
        head_valid = ids_sub[:, 1:] >= 0
        head = selected[:, 1:].masked_fill(~head_valid, -torch.inf)
        normalizer = torch.logsumexp(head, dim=-1, keepdim=True)
        normalizer = torch.where(head_valid.any(-1, keepdim=True), normalizer, 0.0)
        selected = selected - normalizer
        if with_entropy:
            head = selected[:, 1:].masked_fill(~head_valid, -torch.inf)
            entropy = -(head.exp() * torch.where(torch.isfinite(head), head, 0.0)).sum(-1)
    if entropy is None:
        entropy = selected.new_empty((0,))
    elif args.entropy_coef == 0:
        entropy = entropy.detach()
    return selected, kl_lp, entropy


def _eval_pl_from_logits(
    logits_sub: torch.Tensor,
    tok_sub: torch.Tensor,
    *,
    args: Namespace,
    tp_group: Any,
    tp_size: int,
    tp_rank: int,
    with_entropy: bool,
    entropy_requires_grad: bool,
    rollout_sampling_mask: Sequence[RolloutSamplingMask] | None,
    sample_index: int,
    sub_indices: list[int] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    sampling_mask = None
    if rollout_sampling_mask is not None and sub_indices is not None:
        sampling_mask = build_local_sampling_mask(
            logits_sub,
            rollout_sampling_mask[sample_index],
            sub_indices,
            tp_rank=tp_rank,
        )
    if getattr(args, "loss_type", None) == "score_centering" and sampling_mask is None:
        lp, ent = selected_log_probs_and_entropy(
            logits_sub,
            tok_sub.unsqueeze(-1),
            group=tp_group if tp_size > 1 else None,
            vocab_size=getattr(args, "vocab_size", None),
            temperature=args.rollout_temperature,
            chunk_size=args.log_probs_chunk_size,
            with_entropy=with_entropy,
        )
        lp = lp.squeeze(-1)
        if ent is None:
            ent = lp.new_empty((0,))
        elif not entropy_requires_grad:
            ent = ent.detach()
    else:
        lp, ent = calculate_log_probs_and_entropy(
            logits_sub,
            tok_sub,
            tp_group,
            with_entropy=with_entropy,
            entropy_requires_grad=entropy_requires_grad,
            chunk_size=args.log_probs_chunk_size,
            true_on_policy=args.true_on_policy_mode,
            vocab_size=getattr(args, "vocab_size", None),
            sampling_mask=sampling_mask,
            temperature=1.0 if args.true_on_policy_mode else args.rollout_temperature,
            debug_unified_grad_fused_logprob=args.debug_unified_grad_fused_logprob,
        )
        lp = lp.squeeze(-1)
        if ent is None:
            ent = lp.new_empty((0,))
    return lp, ent


class _ChunkedLMHeadTrainFn(torch.autograd.Function):
    """Single-node chunked LM head projection + Score-Centering / Policy logprob autograd Function."""

    @staticmethod
    def forward(
        ctx,
        hidden_bsh: torch.Tensor,
        w_param: torch.Tensor,
        meta: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        args: Namespace = meta["args"]
        batch: RolloutBatch = meta["batch"]
        output_layer: Any = meta["output_layer"]
        runtime_gather_output: bool | None = meta["runtime_gather_output"]
        scale_logits: Callable[[torch.Tensor], torch.Tensor] = meta["scale_logits"]
        fp32_output: bool = meta["fp32_output"]
        mode: str = meta["mode"]
        rollout_sampling_mask: Sequence[RolloutSamplingMask] | None = meta.get("rollout_sampling_mask")

        parallel = get_parallel_state()
        tp_size = parallel.tp.size
        tp_rank = parallel.tp.rank
        tp_group_all = parallel.tp.group
        tp_group_sc = tp_group_all if tp_size > 1 else None
        gather_tp = _should_gather_tp_logits(output_layer, runtime_gather_output, tp_size)
        lm_chunk = int(args.lm_head_chunk_size)

        with_entropy = bool(args.entropy_coef != 0 or args.observe_training_entropy)
        entropy_requires_grad = bool(args.entropy_coef != 0)
        replay = bool(getattr(args, "use_sampling_support_replay", False))
        support_only = replay and not args.use_kl_loss

        include_resp_idx = mode == "score_centering" or rollout_sampling_mask is not None
        chunks = list(
            _iter_response_chunks(
                hidden_bsh.detach(),
                args=args,
                unconcat_tokens=batch["unconcat_tokens"],
                total_lengths=batch["total_lengths"],
                response_lengths=batch["response_lengths"],
                max_seq_lens=batch.get("max_seq_lens"),
                include_response_indices=include_resp_idx,
            )
        )

        primary_list: list[torch.Tensor] = []
        kl_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor] = []
        row_counts: list[int] = []
        sc_width = 1

        with torch.no_grad():
            for sample_idx, (h_chunk, tokens, indices) in enumerate(chunks):
                num_rows = h_chunk.size(0)
                row_counts.append(num_rows)

                if mode == "score_centering":
                    indices_t = torch.as_tensor(list(indices), dtype=torch.long)
                    cand_ids = _candidate_ids(batch, sample_idx, indices_t).to(hidden_bsh.device)
                    full_ids = torch.cat((tokens.unsqueeze(-1), cand_ids), dim=-1)
                    sc_width = full_ids.size(-1)
                    if num_rows == 0:
                        empty_sel = hidden_bsh.new_empty((0, sc_width), dtype=torch.float32)
                        primary_list.append(empty_sel)
                        if args.use_kl_loss:
                            kl_list.append(empty_sel[:, 0])
                        if with_entropy:
                            ent_list.append(hidden_bsh.new_empty((0,), dtype=torch.float32))
                        continue

                    sub_sels: list[torch.Tensor] = []
                    sub_kls: list[torch.Tensor] = []
                    sub_ents: list[torch.Tensor] = []
                    for start in range(0, num_rows, lm_chunk):
                        end = min(start + lm_chunk, num_rows)
                        logits_sub = _project_rows_from_weight(
                            h_chunk[start:end],
                            w_param.detach(),
                            gather_tp=gather_tp,
                            tp_group=tp_group_sc,
                            scale_logits=scale_logits,
                            fp32_output=fp32_output,
                        )
                        sel_s, kl_s, ent_s = _eval_sc_from_logits(
                            logits_sub,
                            full_ids[start:end],
                            args=args,
                            tp_group=tp_group_sc,
                            with_entropy=with_entropy,
                            replay=replay,
                            support_only=support_only,
                        )
                        sub_sels.append(sel_s)
                        if args.use_kl_loss:
                            sub_kls.append(kl_s)
                        if with_entropy:
                            sub_ents.append(ent_s)
                    primary_list.append(torch.cat(sub_sels, dim=0) if len(sub_sels) > 1 else sub_sels[0])
                    if args.use_kl_loss:
                        kl_list.append(torch.cat(sub_kls, dim=0) if len(sub_kls) > 1 else sub_kls[0])
                    if with_entropy:
                        ent_list.append(torch.cat(sub_ents, dim=0) if len(sub_ents) > 1 else sub_ents[0])
                else:
                    resp_idx_list = list(indices) if rollout_sampling_mask is not None else None
                    if num_rows == 0:
                        primary_list.append(hidden_bsh.new_empty((0,), dtype=torch.float32))
                        if with_entropy:
                            ent_list.append(hidden_bsh.new_empty((0,), dtype=torch.float32))
                        continue

                    sub_lps: list[torch.Tensor] = []
                    sub_ents: list[torch.Tensor] = []
                    for start in range(0, num_rows, lm_chunk):
                        end = min(start + lm_chunk, num_rows)
                        logits_sub = _project_rows_from_weight(
                            h_chunk[start:end],
                            w_param.detach(),
                            gather_tp=gather_tp,
                            tp_group=tp_group_sc,
                            scale_logits=scale_logits,
                            fp32_output=fp32_output,
                        )
                        lp_s, ent_s = _eval_pl_from_logits(
                            logits_sub,
                            tokens[start:end],
                            args=args,
                            tp_group=tp_group_all,
                            tp_size=tp_size,
                            tp_rank=tp_rank,
                            with_entropy=with_entropy,
                            entropy_requires_grad=entropy_requires_grad,
                            rollout_sampling_mask=rollout_sampling_mask,
                            sample_index=sample_idx,
                            sub_indices=resp_idx_list[start:end] if resp_idx_list is not None else None,
                        )
                        sub_lps.append(lp_s)
                        if with_entropy:
                            sub_ents.append(ent_s)
                    primary_list.append(torch.cat(sub_lps, dim=0) if len(sub_lps) > 1 else sub_lps[0])
                    if with_entropy:
                        ent_list.append(torch.cat(sub_ents, dim=0) if len(sub_ents) > 1 else sub_ents[0])

            if primary_list:
                primary_cat = torch.cat(primary_list, dim=0)
            else:
                empty_shape = (0, sc_width) if mode == "score_centering" else (0,)
                primary_cat = hidden_bsh.new_empty(empty_shape, dtype=torch.float32)

            kl_cat = torch.cat(kl_list, dim=0) if kl_list else hidden_bsh.new_empty((0,), dtype=torch.float32)
            ent_cat = torch.cat(ent_list, dim=0) if ent_list else hidden_bsh.new_empty((0,), dtype=torch.float32)
            anchor = hidden_bsh.new_zeros((1, 1, 1), dtype=torch.float32)

        ctx.save_for_backward(hidden_bsh, w_param)
        ctx.meta = meta
        ctx.row_counts = row_counts
        ctx.has_kl = bool(mode == "score_centering" and args.use_kl_loss)
        ctx.has_ent = with_entropy
        ctx.entropy_requires_grad = entropy_requires_grad
        return primary_cat, kl_cat, ent_cat, anchor

    @staticmethod
    def backward(
        ctx,
        grad_primary_cat: torch.Tensor | None,
        grad_kl_cat: torch.Tensor | None,
        grad_ent_cat: torch.Tensor | None,
        _grad_anchor: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        hidden_bsh, w_param = ctx.saved_tensors
        meta = ctx.meta
        row_counts: list[int] = ctx.row_counts

        args: Namespace = meta["args"]
        batch: RolloutBatch = meta["batch"]
        output_layer: Any = meta["output_layer"]
        runtime_gather_output: bool | None = meta["runtime_gather_output"]
        scale_logits: Callable[[torch.Tensor], torch.Tensor] = meta["scale_logits"]
        fp32_output: bool = meta["fp32_output"]
        mode: str = meta["mode"]
        rollout_sampling_mask: Sequence[RolloutSamplingMask] | None = meta.get("rollout_sampling_mask")

        parallel = get_parallel_state()
        tp_size = parallel.tp.size
        tp_rank = parallel.tp.rank
        tp_group_all = parallel.tp.group
        tp_group_sc = tp_group_all if tp_size > 1 else None
        gather_tp = _should_gather_tp_logits(output_layer, runtime_gather_output, tp_size)
        lm_chunk = int(args.lm_head_chunk_size)

        with_entropy = ctx.has_ent
        entropy_requires_grad = ctx.entropy_requires_grad
        replay = bool(getattr(args, "use_sampling_support_replay", False))
        support_only = replay and not args.use_kl_loss

        grad_prim_splits = (
            list(grad_primary_cat.split(row_counts, dim=0))
            if grad_primary_cat is not None and row_counts
            else [None] * len(row_counts)
        )
        grad_kl_splits = (
            list(grad_kl_cat.split(row_counts, dim=0))
            if ctx.has_kl and grad_kl_cat is not None and row_counts
            else [None] * len(row_counts)
        )
        grad_ent_splits = (
            list(grad_ent_cat.split(row_counts, dim=0))
            if entropy_requires_grad and with_entropy and grad_ent_cat is not None and row_counts
            else [None] * len(row_counts)
        )

        need_wgrad = bool(w_param.requires_grad)
        grad_acc_fusion = need_wgrad and bool(getattr(output_layer, "gradient_accumulation_fusion", False)) and (
            hasattr(w_param, "__fsdp_param__") or getattr(w_param, "main_grad", None) is not None
        )
        main_grad: torch.Tensor | None = None
        grad_w_fp32: torch.Tensor | None = None
        if need_wgrad:
            if grad_acc_fusion:
                if hasattr(w_param, "__fsdp_param__"):
                    w_param.main_grad = w_param.get_main_grad()
                main_grad = w_param.main_grad
            else:
                grad_w_fp32 = torch.zeros_like(w_param, dtype=torch.float32)

        w_det = w_param.detach()
        include_resp_idx = mode == "score_centering" or rollout_sampling_mask is not None

        with torch.enable_grad():
            hidden_req = hidden_bsh.detach().requires_grad_(True)
            chunks = list(
                _iter_response_chunks(
                    hidden_req,
                    args=args,
                    unconcat_tokens=batch["unconcat_tokens"],
                    total_lengths=batch["total_lengths"],
                    response_lengths=batch["response_lengths"],
                    max_seq_lens=batch.get("max_seq_lens"),
                    include_response_indices=include_resp_idx,
                )
            )

            for sample_idx, (h_chunk, tokens, indices) in enumerate(chunks):
                num_rows = h_chunk.size(0)
                if num_rows == 0:
                    continue

                g_prim_sample = grad_prim_splits[sample_idx]
                g_kl_sample = grad_kl_splits[sample_idx]
                g_ent_sample = grad_ent_splits[sample_idx]

                full_ids = None
                resp_idx_list = None
                if mode == "score_centering":
                    indices_t = torch.as_tensor(list(indices), dtype=torch.long)
                    cand_ids = _candidate_ids(batch, sample_idx, indices_t).to(hidden_bsh.device)
                    full_ids = torch.cat((tokens.unsqueeze(-1), cand_ids), dim=-1)
                elif rollout_sampling_mask is not None:
                    resp_idx_list = list(indices)

                for start in range(0, num_rows, lm_chunk):
                    end = min(start + lm_chunk, num_rows)
                    h_sub = h_chunk[start:end]
                    h_sub_det = h_sub.detach().to(w_det.dtype).contiguous()

                    raw_logits = F.linear(h_sub_det, w_det).detach().requires_grad_(True)
                    proj_logits = (
                        gather_from_tensor_model_parallel_region(raw_logits, group=tp_group_sc)
                        if gather_tp
                        else raw_logits
                    )
                    logits_sub = scale_logits(proj_logits)
                    if fp32_output and logits_sub.dtype != torch.float32:
                        logits_sub = logits_sub.float()

                    outs: list[torch.Tensor] = []
                    g_outs: list[torch.Tensor] = []

                    if mode == "score_centering":
                        assert full_ids is not None
                        sel_s, kl_s, ent_s = _eval_sc_from_logits(
                            logits_sub,
                            full_ids[start:end],
                            args=args,
                            tp_group=tp_group_sc,
                            with_entropy=with_entropy and entropy_requires_grad,
                            replay=replay,
                            support_only=support_only,
                        )
                        if g_prim_sample is not None and sel_s.requires_grad:
                            outs.append(sel_s)
                            g_outs.append(g_prim_sample[start:end])
                        if g_kl_sample is not None and kl_s.numel() > 0 and kl_s.requires_grad:
                            outs.append(kl_s)
                            g_outs.append(g_kl_sample[start:end])
                        if g_ent_sample is not None and ent_s.numel() > 0 and ent_s.requires_grad:
                            outs.append(ent_s)
                            g_outs.append(g_ent_sample[start:end])
                    else:
                        lp_s, ent_s = _eval_pl_from_logits(
                            logits_sub,
                            tokens[start:end],
                            args=args,
                            tp_group=tp_group_all,
                            tp_size=tp_size,
                            tp_rank=tp_rank,
                            with_entropy=with_entropy and entropy_requires_grad,
                            entropy_requires_grad=entropy_requires_grad,
                            rollout_sampling_mask=rollout_sampling_mask,
                            sample_index=sample_idx,
                            sub_indices=resp_idx_list[start:end] if resp_idx_list is not None else None,
                        )
                        if g_prim_sample is not None and lp_s.requires_grad:
                            outs.append(lp_s)
                            g_outs.append(g_prim_sample[start:end])
                        if g_ent_sample is not None and ent_s.numel() > 0 and ent_s.requires_grad:
                            outs.append(ent_s)
                            g_outs.append(g_ent_sample[start:end])

                    if not outs:
                        continue

                    d_raw_logits = torch.autograd.grad(outs, raw_logits, g_outs)[0].to(w_det.dtype).contiguous()
                    if hidden_bsh.requires_grad:
                        grad_h_sub = torch.matmul(d_raw_logits, w_det).to(h_sub.dtype)
                        torch.autograd.backward(h_sub, grad_h_sub, retain_graph=True)

                    if need_wgrad and not getattr(w_param, "zero_out_wgrad", False):
                        if grad_acc_fusion:
                            assert main_grad is not None
                            _accumulate_wgrad_chunk(main_grad, h_sub_det, d_raw_logits)
                        else:
                            assert grad_w_fp32 is not None
                            grad_w_fp32.addmm_(d_raw_logits.float().t(), h_sub_det.float())

        grad_hidden: torch.Tensor | None = None
        if hidden_bsh.requires_grad:
            grad_hidden = hidden_req.grad if hidden_req.grad is not None else torch.zeros_like(hidden_bsh)
            if tp_size > 1 and not gather_tp:
                dist.all_reduce(grad_hidden, group=tp_group_all)

        grad_weight: torch.Tensor | None = None
        if need_wgrad:
            if grad_acc_fusion:
                assert main_grad is not None
                if hasattr(w_param, "grad_added_to_main_grad"):
                    zero_wgrad = bool(getattr(w_param, "zero_out_wgrad", False))
                    if _HAVE_TE_DUMMY_WGRAD and main_grad.is_cuda:
                        grad_weight = get_dummy_wgrad(list(main_grad.shape), hidden_bsh.dtype, zero=zero_wgrad)
                    elif zero_wgrad:
                        grad_weight = torch.zeros(
                            main_grad.shape,
                            dtype=hidden_bsh.dtype,
                            device=hidden_bsh.device,
                            requires_grad=False,
                        )
                    else:
                        grad_weight = torch.empty(
                            main_grad.shape,
                            dtype=hidden_bsh.dtype,
                            device=hidden_bsh.device,
                            requires_grad=False,
                        )
                    w_param.grad_added_to_main_grad = True
                else:
                    grad_weight = None
            else:
                assert grad_w_fp32 is not None
                grad_weight = grad_w_fp32.to(w_param.dtype)

        return grad_hidden, grad_weight, None


@torch.no_grad()
def chunked_forward_only_output_processor(
    *,
    hidden_states: torch.Tensor,
    output_layer: Any,
    output_weight: torch.Tensor | None,
    runtime_gather_output: bool | None,
    context: dict[str, Any],
    scale_logits: Callable[[torch.Tensor], torch.Tensor],
    **_unused: Any,
) -> torch.Tensor:
    args: Namespace = context["args"]
    unconcat_tokens: list[torch.Tensor] = context["unconcat_tokens"]
    total_lengths: list[int] = context["total_lengths"]
    response_lengths: list[int] = context["response_lengths"]
    with_entropy: bool = context["with_entropy"]
    max_seq_lens: list[int] | None = context["max_seq_lens"]
    rollout_sampling_mask: Sequence[RolloutSamplingMask] | None = context["rollout_sampling_mask"]
    fp32_output: bool = context["fp32_output"]

    hidden_bsh = hidden_states.transpose(0, 1).contiguous()
    w_param = _resolve_output_weight(output_layer, output_weight)
    parallel_state = get_parallel_state()
    tp_size = parallel_state.tp.size
    tp_rank = parallel_state.tp.rank
    tp_group_all = parallel_state.tp.group
    tp_group_sc = tp_group_all if tp_size > 1 else None
    gather_tp = _should_gather_tp_logits(output_layer, runtime_gather_output, tp_size)
    lm_chunk = int(args.lm_head_chunk_size)

    log_probs_list: list[torch.Tensor] = []
    entropy_list: list[torch.Tensor] = []

    response_chunks = _iter_response_chunks(
        hidden_bsh,
        args=args,
        unconcat_tokens=unconcat_tokens,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        max_seq_lens=max_seq_lens,
        include_response_indices=rollout_sampling_mask is not None,
    )

    for sample_index, (h_chunk, tokens_chunk, response_indices) in enumerate(response_chunks):
        num_rows = h_chunk.size(0)
        if num_rows == 0:
            log_probs_list.append(h_chunk.new_empty((0,), dtype=torch.float32))
            if with_entropy:
                entropy_list.append(h_chunk.new_empty((0,), dtype=torch.float32))
            continue

        resp_idx_list = list(response_indices) if rollout_sampling_mask is not None else None
        sub_lps: list[torch.Tensor] = []
        sub_ents: list[torch.Tensor] = []
        for start in range(0, num_rows, lm_chunk):
            end = min(start + lm_chunk, num_rows)
            logits_sub = _project_rows_from_weight(
                h_chunk[start:end],
                w_param,
                gather_tp=gather_tp,
                tp_group=tp_group_sc,
                scale_logits=scale_logits,
                fp32_output=fp32_output,
            )
            lp_s, ent_s = _eval_pl_from_logits(
                logits_sub,
                tokens_chunk[start:end],
                args=args,
                tp_group=tp_group_all,
                tp_size=tp_size,
                tp_rank=tp_rank,
                with_entropy=with_entropy,
                entropy_requires_grad=False,
                rollout_sampling_mask=rollout_sampling_mask,
                sample_index=sample_index,
                sub_indices=resp_idx_list[start:end] if resp_idx_list is not None else None,
            )
            sub_lps.append(lp_s)
            if with_entropy:
                sub_ents.append(ent_s)

        log_probs_list.append(torch.cat(sub_lps, dim=0) if len(sub_lps) > 1 else sub_lps[0])
        if with_entropy:
            entropy_list.append(torch.cat(sub_ents, dim=0) if len(sub_ents) > 1 else sub_ents[0])

    res: dict[str, list[torch.Tensor]] = {"log_probs": log_probs_list}
    if with_entropy:
        res["entropy"] = entropy_list

    if args.allgather_cp and parallel_state.cp.size > 1:
        allgather_cp_redistribute(
            res,
            logits=hidden_bsh,
            args=args,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            max_seq_lens=max_seq_lens,
        )
    context["result"] = res
    return hidden_bsh[:, :1, :1].float()


def chunked_train_output_processor(
    *,
    hidden_states: torch.Tensor,
    output_layer: Any,
    output_weight: torch.Tensor | None,
    runtime_gather_output: bool | None,
    context: dict[str, Any],
    scale_logits: Callable[[torch.Tensor], torch.Tensor],
    **_unused: Any,
) -> torch.Tensor:
    args: Namespace = context["args"]
    batch: RolloutBatch = context["batch"]
    fp32_output: bool = context["fp32_output"]

    if args.loss_type not in ("score_centering", "policy_loss"):
        raise ValueError(f"Unsupported loss_type for chunked_train_output_processor: {args.loss_type}")

    hidden_bsh = hidden_states.transpose(0, 1).contiguous()
    w_param = _resolve_output_weight(output_layer, output_weight)

    rollout_sampling_mask = None
    if args.loss_type == "policy_loss" and getattr(args, "use_sampling_support_replay", False):
        from miles.backends.training_utils.data.sampling_mask import get_rollout_sampling_masks

        rollout_sampling_mask = get_rollout_sampling_masks(batch)

    meta = {
        "args": args,
        "batch": batch,
        "output_layer": output_layer,
        "runtime_gather_output": runtime_gather_output,
        "scale_logits": scale_logits,
        "fp32_output": fp32_output,
        "mode": args.loss_type,
        "rollout_sampling_mask": rollout_sampling_mask,
    }
    primary_cat, kl_cat, ent_cat, anchor = _ChunkedLMHeadTrainFn.apply(hidden_bsh, w_param, meta)
    row_counts: list[int] = [
        h_c.size(0)
        for h_c, _, _ in _iter_response_chunks(
            hidden_bsh.detach(),
            args=args,
            unconcat_tokens=batch["unconcat_tokens"],
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
            max_seq_lens=batch.get("max_seq_lens"),
            include_response_indices=False,
        )
    ]

    with_entropy = bool(args.entropy_coef != 0 or args.observe_training_entropy)
    if args.loss_type == "score_centering":
        result: dict[str, list[torch.Tensor]] = {"selected": list(primary_cat.split(row_counts, dim=0))}
        if args.use_kl_loss:
            result["kl_log_probs"] = list(kl_cat.split(row_counts, dim=0))
        if with_entropy:
            result["entropy"] = list(ent_cat.split(row_counts, dim=0))
    else:
        result = {"log_probs": list(primary_cat.split(row_counts, dim=0))}
        if with_entropy:
            result["entropy"] = list(ent_cat.split(row_counts, dim=0))

    parallel = get_parallel_state()
    if args.allgather_cp and parallel.cp.size > 1:
        allgather_cp_redistribute(
            result,
            logits=hidden_bsh,
            args=args,
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
            max_seq_lens=batch.get("max_seq_lens"),
        )

    batch[CHUNKED_LM_HEAD_CACHE_KEY] = result
    return anchor
