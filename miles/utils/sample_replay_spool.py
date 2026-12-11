"""Per-sample GPFS spool-and-unlink storage for R3 (`rollout_routed_experts`) and Score Centering (`rollout_topk_*`).

Why per-sample spooling instead of per-turn SGLang files:
1. Writing one packed binary file per *completed* `Sample` in `RolloutExecutor` (`filled()`) produces ~180x fewer
   files than per-turn SGLang files (only ~500-1,500 live files across 256 shard dirs) and avoids 128-rank GPFS
   metadata contention inside the training microbatch loop.
2. While a completed `Sample` sits in `RolloutExecutor` straggler groups (`asyncio.gather`) or `DefaultDataBuffer`,
   its in-memory R3 + Score Centering footprint is literally 0 bytes (just a ~120B ref-counted handle).
3. When `convert_samples_to_train_data` drains the 256 samples of a step, it reads those 256 files sequentially in
   parallel threads straight into `/dev/shm` `ray.put` (keeping `uint8` R3 + `SparseTopkCandidates` zero-copy for
   all 128 training GPUs) and immediately `unlink`s the consumed spool files.
4. Any rejected / aborted / zero-variance / stale-evicted `Sample` unlinks its spool file immediately via explicit
   buffer hooks AND a `weakref.finalize` GC safety net.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import struct
import uuid
import weakref
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from miles.utils.rollout_topk_logprobs import SparseTopkCandidates

if TYPE_CHECKING:
    from miles.utils.types import Sample

logger = logging.getLogger(__name__)

_MAGIC = b"MSPLv001"
_HEADER_LEN_STRUCT = struct.Struct("<I")
_DISABLED_VALUES = frozenset({"0", "false", "off", "none", "disable", "disabled"})


def _safe_unlink(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.debug("Failed to unlink sample replay spool %s: %s", path, exc)


def resolve_sample_replay_spool_dir() -> Path | None:
    raw = os.environ.get("MILES_SAMPLE_REPLAY_SPOOL_DIR", "").strip()
    if raw:
        if raw.lower() in _DISABLED_VALUES:
            return None
        return Path(raw)
    idx_raw = os.environ.get("SGLANG_INDEXER_REPLAY_DIR", "").strip()
    if idx_raw:
        return Path(idx_raw).parent / "sample_replay_spool"
    return None


def _read_exact_into(fh, buf: memoryview) -> None:
    total = len(buf)
    offset = 0
    while offset < total:
        n = fh.readinto(buf[offset:])
        if not n:
            raise EOFError(f"Unexpected EOF reading sample replay spool (got {offset}/{total} bytes)")
        offset += n


class SampleReplaySpool:
    """Ref-counted handle to a single spooled `(routed_experts, topk_token_ids, topk_log_probs)` file on GPFS."""

    __slots__ = ("path", "has_routed_experts", "has_topk", "has_sampling_mask", "_finalizer", "__weakref__")

    def __init__(
        self,
        path: str,
        *,
        has_routed_experts: bool,
        has_topk: bool,
        has_sampling_mask: bool = False,
    ) -> None:
        self.path = path
        self.has_routed_experts = has_routed_experts
        self.has_topk = has_topk
        self.has_sampling_mask = has_sampling_mask
        self._finalizer = weakref.finalize(self, _safe_unlink, path)

    def __deepcopy__(self, memo: dict[int, Any]) -> SampleReplaySpool:
        # Share the single ref-counted handle across deepcopy/replace so the file stays alive until all copies die.
        memo[id(self)] = self
        return self

    @property
    def alive(self) -> bool:
        return self._finalizer.alive

    def unlink(self) -> None:
        if self._finalizer.alive:
            self._finalizer()

    def load_all(
        self, *, unlink: bool = True
    ) -> tuple[
        np.ndarray | None,
        SparseTopkCandidates | np.ndarray | None,
        SparseTopkCandidates | np.ndarray | None,
        tuple[np.ndarray, np.ndarray] | None,
    ]:
        with open(self.path, "rb", buffering=1024 * 1024) as fh:
            magic = fh.read(len(_MAGIC))
            if magic != _MAGIC:
                raise ValueError(f"Corrupt sample replay spool magic in {self.path}: {magic!r}")
            hlen_raw = fh.read(_HEADER_LEN_STRUCT.size)
            if len(hlen_raw) != _HEADER_LEN_STRUCT.size:
                raise EOFError(f"Truncated sample replay spool header in {self.path}")
            (hlen,) = _HEADER_LEN_STRUCT.unpack(hlen_raw)
            header = json.loads(fh.read(hlen).decode("utf-8"))

            arrays: dict[str, np.ndarray] = {}
            for entry in header["sections"]:
                name = entry["name"]
                shape = tuple(int(x) for x in entry["shape"])
                dtype = np.dtype(entry["dtype"])
                nbytes = int(entry["nbytes"])
                arr = np.empty(shape, dtype=dtype)
                if arr.nbytes != nbytes:
                    raise ValueError(f"Section {name} byte size mismatch: expected {nbytes}, allocated {arr.nbytes}")
                if nbytes > 0:
                    _read_exact_into(fh, memoryview(arr).cast("B"))
                arrays[name] = arr

        r3 = arrays.get("r3")
        sc_mode = header.get("sc_mode")
        if sc_mode == "sparse_v1":
            sc_len = int(header["sc_length"])
            sc_width = int(header["sc_width"])
            rmap = arrays["sc_row_map"]
            sc_ids: SparseTopkCandidates | np.ndarray | None = SparseTopkCandidates(
                length=sc_len,
                width=sc_width,
                fill_value=-1,
                row_map=rmap,
                values=arrays["sc_ids_val"],
            )
            sc_lps: SparseTopkCandidates | np.ndarray | None = SparseTopkCandidates(
                length=sc_len,
                width=sc_width,
                fill_value=-np.inf,
                row_map=rmap,
                values=arrays["sc_lps_val"],
            )
        elif sc_mode == "dense":
            sc_ids = arrays["sc_ids_dense"]
            sc_lps = arrays["sc_lps_dense"]
        else:
            sc_ids = None
            sc_lps = None

        sm_pair: tuple[np.ndarray, np.ndarray] | None = None
        if "sm_ids" in arrays and "sm_offsets" in arrays:
            sm_pair = (arrays["sm_ids"], arrays["sm_offsets"])

        if unlink:
            self.unlink()
        return r3, sc_ids, sc_lps, sm_pair

    def load(
        self, *, unlink: bool = True
    ) -> tuple[
        np.ndarray | None,
        SparseTopkCandidates | np.ndarray | None,
        SparseTopkCandidates | np.ndarray | None,
    ]:
        r3, sc_ids, sc_lps, _ = self.load_all(unlink=unlink)
        return r3, sc_ids, sc_lps


def spool_sample_replay_inplace(sample: Sample, spool_dir: Path | None = None) -> bool:
    """Write `sample`'s R3 and Score Centering arrays into one atomic GPFS spool file and clear them from RAM."""
    if spool_dir is None:
        spool_dir = resolve_sample_replay_spool_dir()
    if spool_dir is None:
        return False

    r3 = sample.rollout_routed_experts
    sc_ids = sample.rollout_topk_token_ids
    sc_lps = sample.rollout_topk_log_probs
    sm = getattr(sample, "rollout_sampling_mask", None)
    if r3 is None and sc_ids is None and sc_lps is None and sm is None:
        return False
    # Boxed Ray ObjectRefs or external string payloads are not spooled
    if r3 is not None and not isinstance(r3, np.ndarray):
        return False

    sections_meta: list[dict[str, Any]] = []
    buffers: list[np.ndarray] = []

    def _add_section(name: str, arr: np.ndarray) -> None:
        c_arr = np.ascontiguousarray(arr)
        sections_meta.append(
            {
                "name": name,
                "shape": list(c_arr.shape),
                "dtype": str(c_arr.dtype),
                "nbytes": int(c_arr.nbytes),
            }
        )
        buffers.append(c_arr)

    has_r3 = r3 is not None
    if has_r3:
        _add_section("r3", r3)

    has_topk = sc_ids is not None or sc_lps is not None
    header: dict[str, Any] = {"v": 1, "sc_mode": None}
    if has_topk:
        if sc_ids is None or sc_lps is None:
            raise ValueError("Sample must carry both rollout_topk_token_ids and rollout_topk_log_probs")
        if isinstance(sc_ids, SparseTopkCandidates) and isinstance(sc_lps, SparseTopkCandidates):
            header["sc_mode"] = "sparse_v1"
            header["sc_length"] = sc_ids.length
            header["sc_width"] = sc_ids.width
            _add_section("sc_row_map", sc_ids.row_map)
            _add_section("sc_ids_val", sc_ids.values)
            _add_section("sc_lps_val", sc_lps.values)
        else:
            d_ids = sc_ids.to_dense() if isinstance(sc_ids, SparseTopkCandidates) else np.asarray(sc_ids)
            d_lps = sc_lps.to_dense() if isinstance(sc_lps, SparseTopkCandidates) else np.asarray(sc_lps)
            header["sc_mode"] = "dense"
            _add_section("sc_ids_dense", d_ids)
            _add_section("sc_lps_dense", d_lps)

    has_sm = sm is not None
    if has_sm:
        sm_ids_t, sm_offsets_t = sm._as_tensors()
        _add_section("sm_ids", sm_ids_t.numpy())
        _add_section("sm_offsets", sm_offsets_t.numpy())

    header["sections"] = sections_meta
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    uid = uuid.uuid4().hex
    shard_dir = spool_dir / uid[:2]
    shard_dir.mkdir(parents=True, exist_ok=True)
    final_path = shard_dir / f"{uid}.spool"
    tmp_path = shard_dir / f".{uid}.spool.tmp"

    try:
        with open(tmp_path, "wb", buffering=1024 * 1024) as fh:
            fh.write(_MAGIC)
            fh.write(_HEADER_LEN_STRUCT.pack(len(header_bytes)))
            fh.write(header_bytes)
            for c_arr in buffers:
                if c_arr.nbytes > 0:
                    fh.write(memoryview(c_arr).cast("B"))
        os.replace(tmp_path, final_path)
    except BaseException:
        _safe_unlink(str(tmp_path))
        raise

    if getattr(sample, "rollout_replay_spool", None) is not None:
        sample.rollout_replay_spool.unlink()
    sample.rollout_replay_spool = SampleReplaySpool(
        str(final_path),
        has_routed_experts=has_r3,
        has_topk=has_topk,
        has_sampling_mask=has_sm,
    )
    sample.rollout_routed_experts = None
    sample.rollout_topk_token_ids = None
    sample.rollout_topk_log_probs = None
    if has_sm:
        sample.rollout_sampling_mask = None
    return True


def materialize_samples_replay_batch(
    samples: Sequence[Sample],
    *,
    unlink: bool = True,
    max_workers: int = 16,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Load R3 and Score Centering arrays for a batch of `Sample`s in parallel and unlink their spool files."""
    n = len(samples)
    r3_out: list[Any] = [s.rollout_routed_experts for s in samples]
    ids_out: list[Any] = [s.rollout_topk_token_ids for s in samples]
    lps_out: list[Any] = [s.rollout_topk_log_probs for s in samples]

    spooled_indices = [i for i, s in enumerate(samples) if getattr(s, "rollout_replay_spool", None) is not None]
    if not spooled_indices:
        return r3_out, ids_out, lps_out

    def _load_idx(idx: int):
        sp: SampleReplaySpool = samples[idx].rollout_replay_spool
        return idx, *sp.load_all(unlink=unlink)

    workers = min(max_workers, len(spooled_indices))
    if workers <= 1:
        loaded_items = [_load_idx(i) for i in spooled_indices]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            loaded_items = list(ex.map(_load_idx, spooled_indices))

    from miles.utils.sampling_mask import RolloutSamplingMask
    import torch

    for idx, r3, sc_ids, sc_lps, sm_pair in loaded_items:
        if r3 is not None:
            r3_out[idx] = r3
        if sc_ids is not None:
            ids_out[idx] = sc_ids
        if sc_lps is not None:
            lps_out[idx] = sc_lps
        if sm_pair is not None and getattr(samples[idx], "rollout_sampling_mask", None) is None:
            samples[idx].rollout_sampling_mask = RolloutSamplingMask(
                ids=torch.as_tensor(sm_pair[0]),
                offsets=torch.as_tensor(sm_pair[1]),
            )
        if unlink:
            samples[idx].rollout_replay_spool = None

    return r3_out, ids_out, lps_out


def cleanup_samples_replay_spool(node: Any) -> int:
    """Recursively unlink any spooled replay files on discarded/rejected `Sample`s or nested groups."""
    removed = 0
    if node is None:
        return 0
    if isinstance(node, (list, tuple)):
        for item in node:
            removed += cleanup_samples_replay_spool(item)
        return removed
    sp = getattr(node, "rollout_replay_spool", None)
    if sp is not None:
        sp.unlink()
        node.rollout_replay_spool = None
        removed += 1
    return removed
