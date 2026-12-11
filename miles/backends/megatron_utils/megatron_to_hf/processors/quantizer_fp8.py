import os
import re

import torch

from miles.utils.fp8_kernel import blockwise_cast_to_fp8_triton

from ...sglang import (
    per_block_cast_to_fp8,
    quant_weight_ue8m0,
    should_deepgemm_weight_requant_ue8m0,
    transform_scale_ue8m0,
)


def _module_path_match(ignored: str, prefix: str) -> bool:
    ignored = ignored.rstrip(".")
    prefix = prefix.rstrip(".")
    if ignored == prefix:
        return True
    if prefix.startswith(ignored + "."):
        return True
    return ("." + ignored + ".") in ("." + prefix + ".")


def _is_module_not_converted(param_name: str, ignored_layers: list[str]) -> bool:
    if not ignored_layers:
        return False
    prefix = param_name[:-len(".weight")] if param_name.endswith(".weight") else param_name
    return any(_module_path_match(ignored, prefix) for ignored in ignored_layers)


def quantize_params_fp8(args, megatron_name, converted_named_params, quantization_config):
    assert quantization_config["quant_method"] == "fp8"
    fmt = quantization_config.get("fmt", "e4m3")
    assert fmt == "e4m3", f"Unsupported FP8 format: {fmt}"
    assert quantization_config["activation_scheme"] == "dynamic"
    weight_block_size = quantization_config.get("weight_block_size", None)
    ignored_layers = (
        quantization_config.get("modules_to_not_convert")
        or quantization_config.get("ignored_layers")
        or []
    )

    decoder_layers_pattern = r"(?:module\.)+decoder\.layers\.(\d+)\.(.+)"
    match = re.match(decoder_layers_pattern, megatron_name)

    if not match:
        # check mtp layers
        mtp_layer_pattern = r"(?:module\.)+mtp\.layers\.(\d+)\.(.+)"
        match = re.match(mtp_layer_pattern, megatron_name)
        if not match:
            return converted_named_params
        layer_idx, rest = match.groups()
        rest = rest.replace("transformer_layer.", "").replace("mtp_model_layer.", "")
    else:
        layer_idx, rest = match.groups()

    # experts
    expert_pattern = r"mlp.experts\.(.+)\.weight(\d+)"
    match = re.match(expert_pattern, rest)
    if match:
        rest, expert_idx = match.groups()
        if rest in [
            "linear_fc1",
            "linear_fc2",
        ]:
            quantize_named_params = []
            for converted_name, param in converted_named_params:
                # skip bf16 weight_scale and input_scale
                # TODO: find a clearer way.
                if converted_name.endswith("_scale"):
                    continue
                if _is_module_not_converted(converted_name, ignored_layers):
                    quantize_named_params.append((converted_name, param))
                else:
                    quantize_named_params.extend(_quantize_param(args, converted_name, param, weight_block_size))

            return quantize_named_params

    # shared expert
    shared_expert_pattern = r"mlp.shared_experts\.(.+)"
    match = re.match(shared_expert_pattern, rest)
    if match:
        rest = match.groups()[0]
        if rest in [
            "linear_fc1.weight",
            "linear_fc2.weight",
        ]:
            quantize_named_params = []
            for converted_name, param in converted_named_params:
                if _is_module_not_converted(converted_name, ignored_layers):
                    quantize_named_params.append((converted_name, param))
                else:
                    quantize_named_params.extend(_quantize_param(args, converted_name, param, weight_block_size))

            return quantize_named_params

    fp8_param_names = [
        "self_attention.linear_proj.weight",
        "self_attention.linear_qkv.weight",
        "mlp.linear_fc1.weight",
        "mlp.linear_fc2.weight",
        # mla
        "self_attention.linear_q_proj.weight",
        "self_attention.linear_q_down_proj.weight",
        "self_attention.linear_q_up_proj.weight",
        "self_attention.linear_kv_down_proj.weight",
        "self_attention.linear_kv_up_proj.weight",
        # DSA indexer
        "self_attention.wq_b.weight",
        # linear attention
        "self_attention.linear_attn.in_proj_qkv.weight",
        "self_attention.linear_attn.in_proj_z.weight",
        "self_attention.linear_attn.out_proj.weight",
        # DeepSeek V4 attention
        "self_attention.linear_kv_proj.weight",
        "self_attention.linear_o_group_proj",
        "self_attention.core_attention.indexer.linear_wq_b.weight",
    ]
    if not getattr(args, "indexer_rope_interleave", False):
        # Non-interleaved indexers keep wk as a standalone FP8 parameter in SGLang.
        fp8_param_names.extend(
            [
                "self_attention.wk.weight",
                "self_attention.core_attention.indexer.linear_wk.weight",
            ]
        )

    if rest in fp8_param_names:
        quantize_named_params = []
        for converted_name, param in converted_named_params:
            if _is_module_not_converted(converted_name, ignored_layers):
                quantize_named_params.append((converted_name, param))
            else:
                quantize_named_params.extend(_quantize_param(args, converted_name, param, weight_block_size))

        return quantize_named_params

    # for other parameters, we just return the original converted_named_params
    return converted_named_params


def _blockwise_cast_to_fp8_cpu(weight: torch.Tensor, weight_block_size: list[int] | tuple[int, int]):
    block_m, block_n = int(weight_block_size[0]), int(weight_block_size[1])
    m, n = weight.shape
    sm = (m + block_m - 1) // block_m
    sn = (n + block_n - 1) // block_n
    padded_m, padded_n = sm * block_m, sn * block_n
    if padded_m != m or padded_n != n:
        x_pad = torch.zeros((padded_m, padded_n), dtype=torch.float32, device=weight.device)
        x_pad[:m, :n] = weight.float()
    else:
        x_pad = weight.float()
    blocks = x_pad.view(sm, block_m, sn, block_n)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    fp8_min = -fp8_max
    scale = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-10) / fp8_max
    qweight = (blocks / scale[:, None, :, None]).clamp(fp8_min, fp8_max).to(torch.float8_e4m3fn)
    qweight = qweight.reshape(padded_m, padded_n)[:m, :n].contiguous()
    return qweight, scale.contiguous()


def _quantize_2d_block(weight_2d: torch.Tensor, weight_block_size, scale_format: str | None):
    if scale_format == "ue8m0":
        return quant_weight_ue8m0(weight_2d, weight_block_size=weight_block_size)
    if (
        weight_2d.is_cuda
        and os.environ.get("NVTE_FP8_BLOCK_SCALING_FP32_SCALES") == "0"
        and per_block_cast_to_fp8 is not None
        and list(weight_block_size) == [128, 128]
    ):
        return per_block_cast_to_fp8(weight_2d)
    if weight_2d.is_cuda:
        return blockwise_cast_to_fp8_triton(weight_2d, weight_block_size)
    return _blockwise_cast_to_fp8_cpu(weight_2d, weight_block_size)


def _resolve_wo_a_num_groups(args, weight: torch.Tensor) -> int | None:
    if weight.ndim == 3:
        return weight.shape[0]
    hf_config = getattr(args, "hf_config", None)
    num_groups = (
        getattr(args, "o_groups", None)
        or getattr(args, "dsv4_o_groups", None)
        or getattr(hf_config, "o_groups", None)
    )
    if num_groups is not None and num_groups > 0 and weight.shape[0] % int(num_groups) == 0:
        return int(num_groups)
    o_lora_rank = (
        getattr(args, "o_lora_rank", None)
        or getattr(args, "dsv4_o_lora_rank", None)
        or getattr(hf_config, "o_lora_rank", None)
    )
    if o_lora_rank is not None and int(o_lora_rank) > 0 and weight.shape[0] % int(o_lora_rank) == 0:
        return weight.shape[0] // int(o_lora_rank)
    return None


def _quantize_param(args, name, weight, weight_block_size):
    assert name.endswith(".weight"), f"Expected weight parameter, got {name}"
    FP8_MIN = torch.finfo(torch.float8_e4m3fn).min
    FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
    if weight_block_size is not None:
        scale_format = _get_scale_format(args, name, weight_block_size)
        is_wo_a_3d = weight.ndim == 3 or (
            name.endswith(".self_attn.wo_a.weight")
            and weight.ndim == 2
            and list(weight_block_size) == [128, 128]
            and os.environ.get("SGLANG_OPT_FP8_WO_A_GEMM", "1").lower() not in ("0", "false")
        )
        num_groups = _resolve_wo_a_num_groups(args, weight) if is_wo_a_3d else None
        if num_groups is not None and (weight.ndim == 3 or weight.shape[0] % num_groups == 0):
            orig_shape = weight.shape
            w_3d = weight if weight.ndim == 3 else weight.reshape(num_groups, weight.shape[0] // num_groups, weight.shape[1])
            q_groups, s_groups = [], []
            for g in range(num_groups):
                qw_g, s_g = _quantize_2d_block(w_3d[g].contiguous(), weight_block_size, scale_format)
                q_groups.append(qw_g)
                s_groups.append(s_g)
            qweight = torch.stack(q_groups, dim=0).reshape(orig_shape).contiguous()
            scale = torch.stack(s_groups, dim=0).contiguous()
            if scale_format == "ue8m0":
                scale = transform_scale_ue8m0(scale, mn=w_3d.shape[1])
        else:
            if weight.ndim != 2:
                raise ValueError(f"Expected 2D or grouped 3D FP8 weight for {name}, got shape {tuple(weight.shape)}")
            qweight, scale = _quantize_2d_block(weight, weight_block_size, scale_format)
            if scale_format == "ue8m0":
                scale = transform_scale_ue8m0(scale, mn=qweight.shape[-2])
        scale_name = name.replace(".weight", ".weight_scale_inv")
    else:
        # per tensor quant
        scale = weight.abs().max().clamp(min=1e-12).to(torch.float32) / FP8_MAX
        qweight = (weight / scale).clamp(min=FP8_MIN, max=FP8_MAX).to(torch.float8_e4m3fn)
        scale = scale.view(1)
        scale_name = name.replace(".weight", ".weight_scale")
    return [(name, qweight), (scale_name, scale)]


def _get_scale_format(args, name, weight_block_size):
    if not (
        should_deepgemm_weight_requant_ue8m0
        and should_deepgemm_weight_requant_ue8m0(weight_block_size=weight_block_size)
    ):
        return None  # use default fp32 scale format

    if ".experts." not in name:
        # Non-MoE linear weights: ue8m0 when deepgemm is enabled
        return "ue8m0"

    # MoE expert weights: only ue8m0 when runner is deep_gemm
    is_deepgemm_moe_backend = args.sglang_moe_runner_backend == "deep_gemm" or (
        args.sglang_moe_runner_backend == "auto" and args.sglang_moe_a2a_backend in ["deepep", "mooncake"]
    )
    return "ue8m0" if is_deepgemm_moe_backend else None
