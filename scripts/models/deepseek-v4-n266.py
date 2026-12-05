import os

try:
    from miles.utils.external_utils.model_args_utils import moe_layer_freq
except ImportError:
    from model_args_utils import moe_layer_freq

# N266 (dmodel_deepseek_v4_flash): 43 layers, 3 dense early layers + 40 MoE layers,
# identity-residual Hyper-Connections (iHC), softmax fp32 router, 0 hash layers.
COMPRESS_RATIOS = "[0,0,4,128,4,128,4,128,4,128,4,128,4,128,4,128,4,128,4,128,4,128,4,128,4,128,4,128,4,128,4,128,4,128,4,128,4,128,4,128,4,128,4]"
SWIGLU_LIMIT_ARGS = "--activation-func-clamp-value 10 --no-bias-swiglu-fusion --no-activation-func-clamp-shared-expert"


def _moe_dispatcher_args(moe_backend: str) -> str:
    """Resolve MoE token dispatcher args: 'alltoall', 'allgather', 'deepep', or 'deepepv2'."""
    if moe_backend == "alltoall":
        return "--moe-token-dispatcher-type alltoall "
    if moe_backend == "allgather":
        return "--moe-token-dispatcher-type allgather "
    if moe_backend in ("deepep", "deepepv2"):
        return f"--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend {moe_backend} "
    raise ValueError(f"Unsupported N266 MoE backend: {moe_backend!r}")


def model_args(
    nlayers: int | None = None,
    rotary_scaling_factor: str | None = None,
    compress_ratios: str = COMPRESS_RATIOS,
    first_k_dense_replace: int = 3,
    moe_backend: str | None = None,
    use_megatron_fsdp: bool = False,
) -> str:
    nlayers = nlayers if nlayers is not None else int(os.environ.get("MODEL_ARGS_NUM_LAYERS") or 43)
    rotary_scaling_factor = (
        rotary_scaling_factor if rotary_scaling_factor is not None else os.environ.get("ROTARY_SCALING_FACTOR") or "16"
    )
    moe_backend = moe_backend or os.environ.get("N266_MOE_BACKEND") or "alltoall"
    dense_layers = min(first_k_dense_replace, nlayers)
    fsdp_args = (
        "--use-megatron-fsdp "
        "--overlap-param-gather "
        "--overlap-grad-reduce "
        if use_megatron_fsdp
        else ""
    )
    return (
        "--disable-bias-linear "
        f"--num-layers {nlayers} "
        "--hidden-size 4096 "
        "--ffn-hidden-size 14336 "
        "--num-attention-heads 64 "
        "--normalization RMSNorm "
        "--position-embedding-type rope "
        "--norm-epsilon 1e-6 "
        "--swiglu "
        "--untie-embeddings-and-output-weights "
        "--vocab-size 129280 "
        "--hidden-dropout 0.0 "
        "--attention-dropout 0.0 "
        # MLA params (reused by V4)
        "--multi-latent-attention "
        "--q-lora-rank 1024 "
        "--kv-lora-rank 512 "
        "--qk-head-dim 512 "
        "--qk-pos-emb-head-dim 64 "
        "--v-head-dim 512 "
        "--qk-layernorm "
        f"--rotary-scaling-factor {rotary_scaling_factor} "
        "--rotary-base 10000 "
        "--original-max-position-embeddings 65536 "
        "--beta-fast 32 "
        "--beta-slow 1 "
        "--attention-softmax-in-fp32 "
        "--no-rope-fusion "
        # MoE
        "--num-experts 256 "
        f"--moe-layer-freq {moe_layer_freq(nlayers=nlayers, first_k_dense_replace=dense_layers)} "
        "--moe-ffn-hidden-size 2048 "
        "--moe-router-topk 6 "
        "--moe-shared-expert-intermediate-size 2048 "
        "--moe-router-pre-softmax "
        "--moe-router-score-function softmax "
        "--moe-router-dtype fp32 "
        "--moe-router-enable-expert-bias "
        "--moe-router-load-balancing-type seq_aux_loss "
        f"{_moe_dispatcher_args(moe_backend)}"
        "--moe-aux-loss-coeff 0 "
        "--moe-grouped-gemm "
        "--moe-router-topk-scaling-factor 1.5 "
        # DSV4 / N266 iHC specific
        "--num-residual-streams 4 "
        "--hyper-connection-residual-mode identity "
        "--mhc-sinkhorn-iterations 20 "
        f"--csa-compress-ratios {compress_ratios} "
        "--csa-compress-rotary-base 160000 "
        "--o-groups 8 "
        "--o-lora-rank 1024 "
        "--moe-n-hash-layers 0 "
        "--csa-window-size 128 "
        # DSA Indexer
        "--dsa-indexer-n-heads 64 "
        "--dsa-indexer-head-dim 128 "
        "--dsa-indexer-topk 512 "
        # V4 model spec (plugin)
        "--spec miles_plugins.models.deepseek_v4.deepseek_v4 get_dsv4_spec "
        f"{SWIGLU_LIMIT_ARGS} "
        f"{fsdp_args}"
    )
