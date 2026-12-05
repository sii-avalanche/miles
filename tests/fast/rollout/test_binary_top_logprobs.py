"""Binary top-k metadata must survive MessagePack and multi-turn accumulation."""

import msgpack
import numpy as np
import pytest

from miles.rollout.generate_utils.rollout_topk_logprobs import append_rollout_topk_logprobs
from miles.utils.types import Sample


def metadata():
    return {
        "output_token_logprobs": [[-0.25, 7, None], [-0.5, 9, None]],
        "output_top_logprobs": {
            "version": 1,
            "shape": [2, 2],
            "ids_i32_le": np.array([[7, 8], [9, -1]], dtype="<i4").tobytes(),
            "logps_f32_le": np.array([[-0.25, -2], [-0.5, -np.inf]], dtype="<f4").tobytes(),
        },
    }


def test_msgpack_roundtrip_and_multiple_turns():
    meta = msgpack.unpackb(msgpack.packb(metadata(), use_bin_type=True), raw=False)
    sample = Sample(index=0)
    append_rollout_topk_logprobs(sample, meta, 2)
    append_rollout_topk_logprobs(sample, meta, 2)
    np.testing.assert_array_equal(sample.rollout_topk_token_ids, [[7, 8], [9, -1]] * 2)
    np.testing.assert_array_equal(sample.rollout_topk_log_probs, [[-0.25, -2], [-0.5, -np.inf]] * 2)


@pytest.mark.parametrize(
    "field,value",
    [
        ("ids_i32_le", "base64-is-not-binary"),
        ("ids_i32_le", b"short"),
        ("shape", [1, 2]),
        ("version", 2),
        ("logps_f32_le", np.array([[-0.25, -2], [-0.5, 0]], dtype="<f4").tobytes()),
        ("logps_f32_le", np.full((2, 2), np.nan, dtype="<f4").tobytes()),
    ],
)
def test_invalid_binary_metadata_is_rejected(field, value):
    meta = metadata()
    meta["output_top_logprobs"][field] = value
    with pytest.raises(ValueError):
        append_rollout_topk_logprobs(Sample(index=0), meta, 2)


def test_existing_json_response_still_supported():
    sample = Sample(index=0)
    append_rollout_topk_logprobs(
        sample,
        {
            "output_token_logprobs": [[-0.25, 7, None]],
            "output_top_logprobs": [[[-0.25, 7, None], [-2, 8, None]]],
        },
        2,
    )
    np.testing.assert_array_equal(sample.rollout_topk_token_ids, [[7, 8]])
