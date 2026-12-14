# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU tests for the streaming mRoPE tracker the engine patch adds
(vllm.v1.streaming.mrope) -- the V2-runner half of streaming sessions."""

from dataclasses import dataclass

import pytest

mrope = pytest.importorskip("vllm.v1.streaming.mrope")
import torch  # noqa: E402
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange  # noqa: E402

StreamingMRopeTracker = mrope.StreamingMRopeTracker
slice_positions_for_evicted_ranges = mrope.slice_positions_for_evicted_ranges
uses_streaming_retention = mrope.uses_streaming_retention


class _FakeMRopeModel:
    """Text tokens get sequential positions on all three axes; an image
    feature of length L occupies L consecutive positions too, so expectations
    stay arithmetic. Records the features it was handed (chunk-relative)."""

    def __init__(self) -> None:
        self.seen_features: list[list[MultiModalFeatureSpec]] = []

    def get_mrope_input_positions(self, input_tokens, mm_features):
        self.seen_features.append(list(mm_features))
        for f in mm_features:
            # Chunk-relative offsets must lie inside the slice we see.
            assert 0 <= f.mm_position.offset < len(input_tokens)
        n = len(input_tokens)
        positions = torch.arange(n, dtype=torch.int64).unsqueeze(0).repeat(3, 1)
        return positions, 0


def _feature(offset: int, length: int, ident: str) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier=ident,
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


def _pos(*cols: int) -> torch.Tensor:
    return torch.tensor(cols, dtype=torch.int64).unsqueeze(0).repeat(3, 1)


def test_fresh_session_numbers_from_zero():
    tracker = StreamingMRopeTracker()
    model = _FakeMRopeModel()
    state = tracker.positions_for_request("s", model, list(range(6)), [])
    assert torch.equal(state.positions, _pos(0, 1, 2, 3, 4, 5))
    assert state.max_cached_position == 5
    assert state.delta == 0
    assert tracker.is_tracked("s")
    assert tracker.max_cached_positions(["s", "other"]) == {"s": 5}


def test_chunk_extension_continues_past_the_watermark():
    tracker = StreamingMRopeTracker()
    model = _FakeMRopeModel()
    tracker.positions_for_request("s", model, list(range(4)), [])
    # Second chunk: prompt grows 4 -> 7, image feature at absolute offset 5.
    state = tracker.positions_for_request(
        "s", model, list(range(7)), [_feature(5, 2, "img1")]
    )
    assert torch.equal(state.positions, _pos(0, 1, 2, 3, 4, 5, 6))
    assert state.max_cached_position == 6
    assert state.delta == 0
    # The model saw the chunk with chunk-relative feature offsets (5 - 4 = 1).
    assert [f.mm_position.offset for f in model.seen_features[-1]] == [1]


def test_eviction_slices_then_chunk_starts_above_watermark():
    tracker = StreamingMRopeTracker()
    model = _FakeMRopeModel()
    tracker.positions_for_request("s", model, list(range(8)), [])
    # Evict tokens [2, 5) -> 5 tokens remain with a gap in position space;
    # then a 3-token chunk arrives: the compacted prompt is 8 tokens long.
    state = tracker.positions_for_request(
        "s",
        model,
        list(range(8)),
        [],
        evicted_token_ranges=[(2, 5)],
    )
    assert torch.equal(state.positions, _pos(0, 1, 5, 6, 7, 8, 9, 10))
    assert state.max_cached_position == 10
    # Decode continues at 11 for sequence index 8.
    assert state.delta == 11 - 8


def test_reprefill_resets_to_dense_positions():
    tracker = StreamingMRopeTracker()
    model = _FakeMRopeModel()
    tracker.positions_for_request("s", model, list(range(8)), [])
    tracker.positions_for_request(
        "s", model, list(range(8)), [], evicted_token_ranges=[(0, 4)]
    )
    state = tracker.positions_for_request(
        "s", model, list(range(5)), [], reset=True
    )
    assert torch.equal(state.positions, _pos(0, 1, 2, 3, 4))
    assert state.max_cached_position == 4
    assert state.delta == 0


def test_shrinking_prompt_without_eviction_is_an_error():
    tracker = StreamingMRopeTracker()
    model = _FakeMRopeModel()
    tracker.positions_for_request("s", model, list(range(8)), [])
    with pytest.raises(ValueError, match="shrank"):
        tracker.positions_for_request("s", model, list(range(5)), [])


def test_drop_forgets_the_session():
    tracker = StreamingMRopeTracker()
    model = _FakeMRopeModel()
    tracker.positions_for_request("s", model, list(range(3)), [])
    tracker.drop("s")
    assert not tracker.is_tracked("s")
    assert tracker.max_cached_positions(["s"]) == {}
    # A re-add after drop (preemption resume) starts fresh.
    state = tracker.positions_for_request("s", model, list(range(3)), [])
    assert state.max_cached_position == 2


def test_empty_prompt_leaves_watermark_unset():
    tracker = StreamingMRopeTracker()
    state = tracker.positions_for_request("s", _FakeMRopeModel(), [], [])
    assert state.positions.shape == (3, 0)
    assert state.max_cached_position == -1
    assert tracker.max_cached_positions(["s"]) == {}


@pytest.mark.parametrize(
    "ranges, expected",
    [
        ([(2, 5)], [0, 1, 5, 6, 7]),
        ([(0, 3)], [3, 4, 5, 6, 7]),
        ([(5, 8)], [0, 1, 2, 3, 4]),
        ([(5, 99)], [0, 1, 2, 3, 4]),
        ([(0, 8)], []),
        ([(0, 2), (0, 2)], [4, 5, 6, 7]),  # sequential index spaces
        ([(6, 4)], [0, 1, 2, 3, 4, 5, 6, 7]),  # empty range ignored
    ],
)
def test_slice_positions_for_evicted_ranges(ranges, expected):
    out = slice_positions_for_evicted_ranges(_pos(*range(8)), ranges)
    assert out[0].tolist() == expected
    assert out.shape[0] == 3


@dataclass
class _Retention:
    reprefill_threshold: float


class _Params:
    def __init__(self, extra_args):
        self.extra_args = extra_args


def test_uses_streaming_retention():
    assert not uses_streaming_retention(None)
    assert not uses_streaming_retention(_Params(None))
    assert not uses_streaming_retention(_Params({}))
    assert not uses_streaming_retention(_Params({"streaming_retention": None}))
    assert uses_streaming_retention(
        _Params({"streaming_retention": {"reprefill_threshold": 0.8}})
    )
    assert not uses_streaming_retention(
        _Params({"streaming_retention": {"reprefill_threshold": 1.0}})
    )
    assert uses_streaming_retention(
        _Params({"streaming_retention": _Retention(0.5)})
    )
    assert not uses_streaming_retention(
        _Params({"streaming_retention": {"reprefill_threshold": "nan?"}})
    )
