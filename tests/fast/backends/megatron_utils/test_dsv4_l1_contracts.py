from argparse import ArgumentParser, Namespace
import builtins
from dataclasses import dataclass
import json
from unittest.mock import patch

import pytest
import torch

from miles.backends.megatron_utils.megatron_to_hf.deepseekv4 import (
    _is_identity_hc,
    assert_deepseekv4_conversion_complete,
    convert_deepseekv4_to_hf,
    reset_deepseekv4_conversion_state,
)
from miles.backends.megatron_utils.megatron_to_hf.processors.quantizer_fp8 import quantize_params_fp8
from miles_plugins.mbridge.deepseek_v4 import DeepseekV4SafeTensorIO, _temporary_default_dtype
from miles_plugins.models.deepseek_v4.arguments import (
    DSV4_SPEC_MODULE,
    add_dsv4_arguments,
    normalize_dsv4_args,
)
from miles_plugins.models.deepseek_v4.hyper_connection import (
    IdentityHyperConnectionModule,
    _IHCAggregateInto,
)
from miles_plugins.models.deepseek_v4.indexer_replay import _canonical_sort_topk


def test_ihc_aggregate_into_preserves_detached_arena_and_matches_autograd():
    torch.manual_seed(42)
    s, b, n, c = 5, 2, 4, 16
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(s, b, n * c, dtype=dtype, requires_grad=True)
        h_pre = torch.randn(s, b, n, dtype=torch.float32, requires_grad=True)
        grad_out = torch.randn(s, b, c, dtype=dtype)

        arena_buf = torch.empty(s, b, c, dtype=dtype)
        assert not arena_buf.requires_grad
        arena_ptr = arena_buf.data_ptr()

        y = _IHCAggregateInto.apply(x, h_pre, arena_buf)
        assert not arena_buf.requires_grad, "Detached caller arena buffer must remain requires_grad=False"
        assert y.requires_grad
        assert y.data_ptr() == arena_ptr
        assert torch.equal(arena_buf, y.detach())

        y.backward(grad_out)
        grad_x_got = x.grad.clone()
        grad_h_got = h_pre.grad.clone()

        # Reference PyTorch eager autograd
        x_ref = x.detach().clone().requires_grad_(True)
        h_ref = h_pre.detach().clone().requires_grad_(True)
        y_ref = torch.sum(h_ref.float().unsqueeze(-1) * x_ref.view(s, b, n, c).float(), dim=2).to(dtype)
        y_ref.backward(grad_out)

        assert torch.equal(y.detach(), y_ref.detach())
        assert torch.allclose(grad_x_got.float(), x_ref.grad.float(), atol=0.0, rtol=0.0)
        assert torch.allclose(grad_h_got, h_ref.grad, atol=1e-6, rtol=1e-6)

        # Arena buffer remains reusable across subsequent recompute passes
        y2 = _IHCAggregateInto.apply(x_ref, h_ref, arena_buf)
        assert not arena_buf.requires_grad
        assert y2.data_ptr() == arena_ptr

    # Reject non-detached `out`
    bad_out = torch.empty(s, b, c, requires_grad=True)
    with pytest.raises(ValueError, match="detached"):
        _IHCAggregateInto.apply(
            torch.randn(s, b, n * c, requires_grad=True),
            torch.randn(s, b, n, requires_grad=True),
            bad_out,
        )


def test_ihc_module_reads_hc_eps_from_config():
    from megatron.core.transformer.transformer_config import TransformerConfig

    cfg_default = TransformerConfig(num_layers=1, hidden_size=32, num_attention_heads=4)
    mod_default = IdentityHyperConnectionModule(cfg_default, layer_number=1)
    assert mod_default.compute_h_eps == pytest.approx(1e-6)

    cfg_custom = TransformerConfig(num_layers=1, hidden_size=32, num_attention_heads=4)
    cfg_custom.hc_eps = 1e-5
    mod_custom = IdentityHyperConnectionModule(cfg_custom, layer_number=1)
    assert mod_custom.compute_h_eps == pytest.approx(1e-5)


def test_canonical_sort_topk_handles_all_negative_sentinels_stably():
    inp = torch.tensor(
        [
            [12, -1, 4, -2, 4, 0, -9],
            [-2, -1, 7, 3, -5, 3, 1],
        ],
        dtype=torch.int32,
    )
    out = _canonical_sort_topk(inp)
    assert torch.equal(
        out,
        torch.tensor(
            [
                [0, 4, 4, 12, -1, -2, -9],
                [1, 3, 3, 7, -2, -1, -5],
            ],
            dtype=torch.int32,
        ),
    )


def test_is_identity_hc_caches_config_json_reads_and_asserts_pending_alphas(tmp_path):
    reset_deepseekv4_conversion_state()
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"hc_residual_mode": "identity"}), encoding="utf-8")

    args = Namespace(hf_checkpoint=str(tmp_path))
    real_open = builtins.open
    read_count = 0

    def counting_open(file, *open_args, **open_kwargs):
        nonlocal read_count
        if str(file) == str(cfg_file):
            read_count += 1
        return real_open(file, *open_args, **open_kwargs)

    with patch("builtins.open", side_effect=counting_open):
        results = [_is_identity_hc(args) for _ in range(100)]

    assert all(results)
    assert read_count == 1, f"Expected config.json to be read once across 100 calls, got {read_count}"

    # Verify incomplete alpha packing is caught by assert_deepseekv4_conversion_complete()
    out1 = convert_deepseekv4_to_hf(
        args,
        "module.module.decoder.layers.0.self_attention_hyper_connection.alpha_pre",
        torch.tensor([0.01]),
    )
    assert out1 == []
    with pytest.raises(AssertionError, match="Incomplete DeepSeek-V4 hyper-connection alpha"):
        assert_deepseekv4_conversion_complete()

    out2 = convert_deepseekv4_to_hf(
        args,
        "module.module.decoder.layers.0.self_attention_hyper_connection.alpha_post",
        torch.tensor([0.02]),
    )
    assert len(out2) == 1 and out2[0][0] == "model.layers.0.hc_attn_scale"
    assert torch.allclose(out2[0][1], torch.tensor([0.01, 0.02]))
    assert_deepseekv4_conversion_complete()
    reset_deepseekv4_conversion_state()


def test_mbridge_default_dtype_restored_on_exception(tmp_path):
    prev = torch.get_default_dtype()
    assert prev == torch.float32

    with pytest.raises(RuntimeError, match="boom"):
        with _temporary_default_dtype(torch.bfloat16):
            assert torch.get_default_dtype() == torch.bfloat16
            raise RuntimeError("boom")
    assert torch.get_default_dtype() == prev

    # Also test DeepseekV4SafeTensorIO.load_some_hf_weight CUDA branch when safe_open raises
    io_obj = DeepseekV4SafeTensorIO.__new__(DeepseekV4SafeTensorIO)
    io_obj.hf_dir = str(tmp_path)
    io_obj.index = {"model.layers.0.self_attn.wq_a.weight": "missing.safetensors"}
    with patch("torch.cuda.is_available", return_value=True):
        with pytest.raises(Exception):
            io_obj.load_some_hf_weight(["model.layers.0.self_attn.wq_a.weight"])
    assert torch.get_default_dtype() == prev


def test_dsv4_arguments_external_sequence_packing_and_canonical_hc_dest():
    # Simulate Megatron parser already registering --hyper-connection-residual-mode with conflict_handler='error'
    parser = ArgumentParser(conflict_handler="error")
    parser.add_argument("--hyper-connection-residual-mode", type=str, default="sinkhorn")
    parser.add_argument("--tensor-model-parallel-size", type=int, default=1)
    parser.add_argument("--context-parallel-size", type=int, default=4)
    parser.add_argument("--dsa-kernel-backend", default=None)
    parser.add_argument("--spec", nargs="*", default=[DSV4_SPEC_MODULE, "get_dsv4_spec"])
    add_dsv4_arguments(parser)

    args = parser.parse_args(["--hyper-connection-residual-mode", "identity"])
    normalize_dsv4_args(args)
    assert args.hyper_connection_residual_mode == "identity"
    assert args.hc_residual_mode == "identity"
    assert getattr(args, "sequence_packing_scheduler", None) is None
    assert args.external_sequence_packing is True

    # Backward-compat --hc-residual-mode alias also sets hyper_connection_residual_mode
    args_alias = parser.parse_args(["--hc-residual-mode", "manifold"])
    normalize_dsv4_args(args_alias)
    assert args_alias.hyper_connection_residual_mode == "sinkhorn"
    assert args_alias.hc_residual_mode == "sinkhorn"

    # Verify dataclass field propagation works both with and without external_sequence_packing field
    @dataclass
    class OlderConfig:
        hyper_connection_residual_mode: str = "sinkhorn"

    @dataclass
    class NewerConfig:
        hyper_connection_residual_mode: str = "sinkhorn"
        external_sequence_packing: bool = False

    for cls, expected_ext in ((OlderConfig, None), (NewerConfig, True)):
        import dataclasses

        kw = {f.name: getattr(args, f.name) for f in dataclasses.fields(cls) if hasattr(args, f.name)}
        cfg = cls(**kw)
        assert cfg.hyper_connection_residual_mode == "identity"
        assert getattr(cfg, "external_sequence_packing", None) is expected_ext


def test_quantizer_fp8_wo_a_ignored_and_grouped_3d():
    args = Namespace(
        o_groups=4,
        o_lora_rank=256,
        sglang_moe_runner_backend="triton",
        sglang_moe_a2a_backend="none",
    )
    weight_2d = torch.randn(4 * 256, 512, dtype=torch.bfloat16)
    megatron_name = "module.module.decoder.layers.0.self_attention.linear_o_group_proj"
    converted = [("model.layers.0.self_attn.wo_a.weight", weight_2d)]

    # 1. Bypassed when self_attn / wo_a is in ignored_layers (current MoE-FP8 models)
    q_ignored = quantize_params_fp8(
        args,
        megatron_name,
        converted,
        {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "ignored_layers": ["self_attn"],
        },
    )
    assert len(q_ignored) == 1
    assert q_ignored[0][0] == "model.layers.0.self_attn.wo_a.weight"
    assert q_ignored[0][1].dtype == torch.bfloat16

    # 2. Quantized with 3D grouped block scale when NOT ignored
    with patch("miles.backends.megatron_utils.megatron_to_hf.processors.quantizer_fp8._get_scale_format", return_value=None):
        q_active = quantize_params_fp8(
            args,
            megatron_name,
            converted,
            {
                "quant_method": "fp8",
                "fmt": "e4m3",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "ignored_layers": [],
            },
        )
    assert len(q_active) == 2
    (w_name, qw), (s_name, qs) = q_active
    assert w_name == "model.layers.0.self_attn.wo_a.weight"
    assert qw.dtype == torch.float8_e4m3fn
    assert qw.shape == (1024, 512)
    assert s_name == "model.layers.0.self_attn.wo_a.weight_scale_inv"
    assert qs.shape == (4, 2, 4)
    assert qs.dtype == torch.float32
