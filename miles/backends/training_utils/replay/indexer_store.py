"""Read ordered, request-local DSA selections for the current contiguous CP shard."""
import os
import re
from pathlib import Path

import numpy as np
import torch
import zstandard

from miles.backends.training_utils.parallel import get_parallel_state


def load_interval(destination, manifest, lo, hi, root):
    """Copy [lo, hi) within one immutable request suffix to a local tensor."""
    if manifest["format"] not in ("indexer-zstd-v1", "indexer-zstd-v2") or not re.fullmatch("[0-9a-f]{32}", manifest["key"]):
        raise ValueError("Invalid indexer replay object")
    layers, width = manifest["layers"], manifest["width"]
    rows, block = manifest["rows"], manifest["block_rows"]
    offsets = manifest["offsets"]
    if not (0 <= lo < hi <= rows and block > 0 and len(offsets) == (rows + block - 1)//block + 1):
        raise ValueError("Invalid indexer replay block geometry")
    if destination.shape != (hi-lo, layers, width):
        raise ValueError("Indexer replay layer/width mismatch")
    decompressor = zstandard.ZstdDecompressor()
    with (root / manifest["key"]).open("rb") as f:
        if offsets[0] != 0 or offsets[-1] != os.fstat(f.fileno()).st_size:
            raise ValueError("Incomplete indexer replay object")
        for i in range(lo//block, (hi-1)//block+1):
            a, b = max(lo, i*block), min(hi, (i+1)*block)
            f.seek(offsets[i])
            count = offsets[i+1]-offsets[i]
            if count <= 0:
                raise ValueError("Invalid indexer replay frame")
            raw = decompressor.decompress(f.read(count), max_output_size=min(block, rows-i*block)*layers*width*4)
            values = np.frombuffer(raw,dtype="<i4").reshape(min(block, rows-i*block),layers,width)
            destination[a-lo:b-lo].numpy()[:] = values[a-i*block:b-i*block]


def _validate_manifest_interval(manifest, lo, hi, layers, width, root):
    """Fail-fast validation of zstd indexer manifest metadata without decompressing payload."""
    if manifest["format"] not in ("indexer-zstd-v1", "indexer-zstd-v2") or not re.fullmatch("[0-9a-f]{32}", manifest["key"]):
        raise ValueError("Invalid indexer replay object")
    if manifest["layers"] != layers or manifest["width"] != width:
        raise ValueError("Indexer replay layer/width mismatch")
    rows, block = manifest["rows"], manifest["block_rows"]
    offsets = manifest["offsets"]
    if not (0 <= lo < hi <= rows and block > 0 and len(offsets) == (rows + block - 1) // block + 1):
        raise ValueError("Invalid indexer replay block geometry")
    fpath = root / manifest["key"]
    st_size = fpath.stat().st_size
    if offsets[0] != 0 or offsets[-1] != st_size:
        raise ValueError("Incomplete indexer replay object")


class _LazyMicrobatchIndexer:
    """Decompresses a single microbatch's [local_rows, stream_count, width] DSA Top-K tensor on demand
    and frees it immediately once all registered layer streams on this rank have consumed it.
    """

    __slots__ = (
        "_local_rows",
        "_stream_count",
        "_width",
        "_root",
        "_intervals",
        "_expected_streams",
        "_fwd_buf",
        "_fwd_seen",
        "_bwd_buf",
        "_bwd_seen",
    )

    def __init__(
        self,
        local_rows: int,
        stream_count: int,
        width: int,
        root: Path,
        intervals: list[tuple[int, int, dict, int, int]],
        expected_streams: int,
    ):
        self._local_rows = local_rows
        self._stream_count = stream_count
        self._width = width
        self._root = root
        self._intervals = intervals
        self._expected_streams = max(1, expected_streams)
        self._fwd_buf: torch.Tensor | None = None
        self._fwd_seen: set[int] = set()
        self._bwd_buf: torch.Tensor | None = None
        self._bwd_seen: set[int] = set()

    def _materialize(self) -> torch.Tensor:
        selected = torch.full(
            (self._local_rows, self._stream_count, self._width),
            -1,
            dtype=torch.int32,
        )
        for dst_lo, dst_hi, manifest, src_lo, src_hi in self._intervals:
            load_interval(selected[dst_lo:dst_hi], manifest, src_lo, src_hi, self._root)
        return selected

    def reset(self, mode: str = "all") -> None:
        if mode in ("all", "forward"):
            self._fwd_buf = None
            self._fwd_seen.clear()
        if mode in ("all", "backward"):
            self._bwd_buf = None
            self._bwd_seen.clear()

    def pop_stream(self, stream_idx: int, direction: str) -> torch.Tensor:
        if direction == "forward":
            if self._fwd_buf is None or stream_idx in self._fwd_seen:
                self._fwd_buf = self._materialize()
                self._fwd_seen.clear()
            out = self._fwd_buf[:, stream_idx]
            self._fwd_seen.add(stream_idx)
            if len(self._fwd_seen) >= self._expected_streams:
                self._fwd_buf = None
                self._fwd_seen.clear()
            return out
        else:
            if self._bwd_buf is None or stream_idx in self._bwd_seen:
                self._bwd_buf = self._materialize()
                self._bwd_seen.clear()
            out = self._bwd_buf[:, stream_idx]
            self._bwd_seen.add(stream_idx)
            if len(self._bwd_seen) >= self._expected_streams:
                self._bwd_buf = None
                self._bwd_seen.clear()
            return out


def fill_local_indexer(args, models, iterators, microbatches, rollout_data, manager):
    state = get_parallel_state()
    cp, rank = state.cp.size, state.cp.rank
    unit = state.tp.size * args.data_pad_size_multiplier * cp
    root = Path(os.environ["SGLANG_INDEXER_REPLAY_DIR"])
    key = "rollout_indexer_refs"
    if not args.allgather_cp or args.qkv_format != "thd" or not manager.replays:
        raise ValueError("File-backed indexer replay requires registered contiguous packed CSA layers")
    for it in iterators:
        it.reset()
    stream_count = args.rollout_indexer_topk_num_streams
    if stream_count is None:
        ratios = getattr(args, "compress_ratios", None) or getattr(args, "csa_compress_ratios", None)
        if ratios and 4 in ratios:
            stream_count = sum(1 for r in ratios if r == 4)
        else:
            stream_count = len(manager.replays)
    width = args.dsa_indexer_topk
    replay_streams: list[tuple[object, int]] = []
    for replay_idx, replay in enumerate(manager.replays):
        s_idx = replay.stream_idx if replay.stream_idx is not None else replay_idx
        if not 0 <= s_idx < stream_count:
            raise AssertionError(
                f"replay stream_idx {s_idx} out of range (replay_data has {stream_count} streams)"
            )
        replay_streams.append((replay, s_idx))
    unique_stream_count = len({s_idx for _, s_idx in replay_streams})

    for _ in range(sum(microbatches)):
        batch = iterators[0].get_next([key, "tokens"])
        total = sum(map(len, batch["tokens"]))
        local_rows = ((total+unit-1)//unit)*unit//cp
        start = rank*local_rows
        intervals: list[tuple[int, int, dict, int, int]] = []
        sample_start = 0
        for refs, tokens in zip(batch[key],batch["tokens"],strict=True):
            n = len(tokens)
            pos = 0
            for m in refs:
                visible = m.get("visible", m["rows"])
                if m["start"] != pos or not 0 <= visible <= m["rows"]:
                    raise ValueError("Non-contiguous indexer replay segments")
                offset = sample_start + pos
                a = max(start, offset)
                b = min(start+local_rows, offset+visible)
                if a < b:
                    _validate_manifest_interval(m, a-offset, b-offset, stream_count, width, root)
                    intervals.append((a-start, b-start, m, a-offset, b-offset))
                pos += visible
            if pos != n-1:
                raise ValueError(f"Indexer replay covers {pos} rows for {n} tokens")
            sample_start += n
        lazy_mb = _LazyMicrobatchIndexer(
            local_rows=local_rows,
            stream_count=stream_count,
            width=width,
            root=root,
            intervals=intervals,
            expected_streams=unique_stream_count,
        )
        for idx_r, (replay, s_idx) in enumerate(replay_streams):
            replay.record_lazy(
                lambda direction, _mb=lazy_mb, _s=s_idx: _mb.pop_stream(_s, direction),
                reset_hook=lazy_mb.reset if idx_r == 0 else None,
            )
    del rollout_data[key]
    for it in iterators:
        it.reset()
