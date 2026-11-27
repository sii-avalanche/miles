import argparse


def add_hy_v4_flash_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register HY4-Flash specific training arguments for Megatron/Miles."""
    group = parser.add_argument_group(title="hy_v4_flash")
    group.add_argument(
        "--hy4-flash-swa-num-attention-heads",
        type=int,
        default=64,
        help="Number of attention heads for sliding-window attention layers in HY4-Flash.",
    )
    group.add_argument(
        "--hy4-flash-sliding-window",
        type=int,
        default=512,
        help="Sliding window size for SWA layers in HY4-Flash.",
    )
    group.add_argument(
        "--hy4-flash-routed-expert-hidden-size",
        type=int,
        default=1536,
        help="Latent hidden size for routed experts in HY4-Flash LatentMoE.",
    )
    group.add_argument(
        "--hy4-flash-hc-mult",
        type=int,
        default=4,
        help="Number of residual streams for Identity Hyper-Connections (iHC).",
    )
    group.add_argument(
        "--hy4-flash-hc-magnitude",
        type=float,
        default=2.0,
        help="Magnitude scale for iHC gating.",
    )
    group.add_argument(
        "--hy4-flash-hc-eps",
        type=float,
        default=1e-6,
        help="Epsilon for iHC RMS normalization.",
    )
    group.add_argument(
        "--hy4-flash-freeze-engram",
        action="store_true",
        default=True,
        help="Freeze the 63.5B Engram n-gram embedding tables during RL (recommended).",
    )
    group.add_argument(
        "--no-hy4-flash-freeze-engram",
        action="store_false",
        dest="hy4_flash_freeze_engram",
        help="Unfreeze Engram embedding tables (requires significantly more optimizer memory).",
    )
    group.add_argument(
        "--hy4-flash-compress-ratio",
        type=int,
        default=4,
        help="Group compression ratio for HY4-Flash CompressedIndexer on DSA layers.",
    )
    group.add_argument(
        "--hy4-flash-index-n-heads",
        type=int,
        default=16,
        help="Number of heads in HY4-Flash CompressedIndexer.",
    )
    group.add_argument(
        "--hy4-flash-index-head-dim",
        type=int,
        default=128,
        help="Head dimension in HY4-Flash CompressedIndexer.",
    )
    group.add_argument(
        "--hy4-flash-index-topk",
        type=int,
        default=2048,
        help="Top-k candidate tokens selected by HY4-Flash CompressedIndexer.",
    )
    return parser
