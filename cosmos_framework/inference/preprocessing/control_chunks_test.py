# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Route contract of the Transfer chunk geometry and per-chunk control / target items (RF-032-4 T2).

Legacy oracle: ``cosmos3/transfer.py`` at T (f29a23915ed) -- ``_get_num_chunks`` (:356-367), the control weight normalisation
(:881-889), the chunk rounding (:2047-2049), the full-clip padding (:2062-2064), the prompt arguments (:2111-2120) and the
per-chunk control / target items (:2159-2207). The nodes pin the original's arithmetic on CPU tensors: the bf16 cast before the
``/127.5 - 1.0``, the reflection padding, the first-chunk prefix and its last-frame fill.
"""

import pydantic
import pytest
import torch

from cosmos_framework.inference.preprocessing import control_chunks
from cosmos_framework.inference.preprocessing.control_media import (
    pad_temporal_frames,
    uint8_to_normalized_float,
)
from cosmos_framework.inference.preprocessing.control_requests import TransferSampleInputs
from cosmos_framework.inference.preprocessing.omni_requests import TransferHintKey
from cosmos_framework.inference.preprocessing.transfer_geometry import TransferGeometry

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

# The executor's control request keys, spelled out: the inference layer never imports the trainer package (SPEC I-1). The one key a
# chunk request omits is the optional view count (the executor defaults it to one view per item).
_REQUEST_KEYS = {
    "items",
    "weights",
    "target",
    "condition_frame_indexes",
    "share_vision_temporal_positions",
    "control_guidance",
    "control_guidance_interval",
}


class _Sample(pydantic.BaseModel):
    """The fields of OmniSampleArgs this module reads (pydantic, so ``model_copy(update=...)`` is the real call)."""

    prompt: str = "A red cube."
    num_frames: int = 1
    fps: int = 24
    autoregressive: bool = True
    share_vision_temporal_positions: bool | None = None
    control_guidance: float = 1.0
    control_guidance_interval: tuple[float, float] | None = None


def _ramp(frames: int, *, seed: int = 0) -> torch.Tensor:
    """A deterministic uint8 [3,frames,16,16] clip whose every frame differs."""
    values = (torch.arange(3 * frames * 16 * 16, dtype=torch.int64) * 7 + seed * 31) % 256
    return values.to(torch.uint8).reshape(3, frames, 16, 16)


def _inputs(
    *, total_frames: int = 5, input_frames: torch.Tensor | None = None, weights: tuple[float, float] = (3.0, 7.0)
) -> TransferSampleInputs:
    return TransferSampleInputs(
        hints={
            TransferHintKey.EDGE: _ramp(total_frames, seed=1),
            TransferHintKey.SEG: _ramp(total_frames, seed=2),
        },
        weights={TransferHintKey.EDGE: weights[0], TransferHintKey.SEG: weights[1]},
        input_frames=input_frames,
        input_fps=12.0,
        output_fps=12.0,
        original_hw=(16, 16),
        aspect_ratio="1,1",
        height=16,
        width=16,
        total_frames=total_frames,
    )


def _items(inputs: TransferSampleInputs, *, geometry: control_chunks.ChunkGeometry, first: int = 0):
    """The first chunk, as the original's loop builds it at chunk_id 0."""
    return control_chunks.chunk_items(
        inputs,
        chunk_id=0,
        geometry=geometry,
        num_first_chunk_conditional_frames=first,
        num_conditional_frames=1,
        previous_output=None,
    )


def test_normalize_control_weights_matches_legacy_arithmetic() -> None:
    # transfer.py:886-889: all weights non-negative, a positive sum, each divided by the sum.
    assert control_chunks.normalize_control_weights([1.0]) == [1.0]
    assert control_chunks.normalize_control_weights([0.3, 0.7]) == [0.3 / 1.0, 0.7 / 1.0]
    assert control_chunks.normalize_control_weights([2.0, 6.0]) == [0.25, 0.75]
    with pytest.raises(AssertionError, match="control_weights must all be non-negative, got"):
        control_chunks.normalize_control_weights([1.0, -1.0])
    with pytest.raises(AssertionError, match="control_weights must have a positive sum, got"):
        control_chunks.normalize_control_weights([0.0, 0.0])


@pytest.mark.parametrize(
    "args,expected",
    [
        ((17, 93, 1, 4), (93, 1, 93)),
        ((5, 93, 1, 4), (93, 1, 93)),
        ((1, 93, 1, 4), (1, 1, 1)),  # a single frame is a one-frame chunk (transfer.py:2047)
        ((100, 101, 1, 4), (101, 1, 101)),
        ((200, 93, 1, 4), (93, 3, 92)),
        ((121, 121, 1, 4), (121, 1, 121)),
        ((200, 90, 1, 4), (93, 3, 92)),  # the chunk length rounds up to 4k + 1 (transfer.py:2048)
    ],
)
def test_chunk_geometry_restates_the_legacy_rules(
    args: tuple[int, int, int, int], expected: tuple[int, int, int]
) -> None:
    geometry = control_chunks.chunk_geometry(*args)
    assert (geometry.chunk_frames, geometry.num_chunks, geometry.stride) == expected


def test_chunk_geometry_refuses_a_stride_without_new_frames() -> None:
    # transfer.py:362-364: the conditional frames must leave room for new ones; 5 conditional of a 5-frame chunk do not.
    with pytest.raises(ValueError, match="num_conditional_frames must be smaller than num_video_frames_per_chunk"):
        control_chunks.chunk_geometry(200, 5, 5, 4)


def test_chunk_items_pad_and_normalise_as_the_original() -> None:
    inputs = _inputs()
    geometry = control_chunks.chunk_geometry(5, 9, 1, 4)
    assert geometry.chunk_frames == 9
    chunk = _items(inputs, geometry=geometry)
    assert len(chunk.controls) == 2
    for control, frames in zip(chunk.controls, inputs.hints.values(), strict=True):
        expected = uint8_to_normalized_float(pad_temporal_frames(frames, 9))
        assert control.dtype == torch.bfloat16 and control.shape == (3, 9, 16, 16)
        assert torch.equal(control, expected)
    # No first-chunk conditioning: the target is the control-shaped zeros of the original's torch.zeros_like (bf16).
    assert chunk.target.dtype == torch.bfloat16 and chunk.target.shape == (3, 9, 16, 16)
    assert torch.equal(chunk.target, torch.zeros(3, 9, 16, 16, dtype=torch.bfloat16))
    assert chunk.current_conditional_frames == 0
    assert (chunk.start_frame, chunk.end_frame) == (0, 5)


def test_first_chunk_prefix_and_fill() -> None:
    input_frames = _ramp(5, seed=3)
    inputs = _inputs(input_frames=input_frames)
    geometry = control_chunks.chunk_geometry(5, 9, 1, 4)
    chunk = _items(inputs, geometry=geometry, first=2)
    assert chunk.current_conditional_frames == 2
    assert chunk.target.dtype == torch.bfloat16 and chunk.target.shape == (3, 9, 16, 16)
    # The prefix is the input's first frames through the bf16 cast-then-scale (transfer.py:2183-2187) ...
    assert torch.equal(chunk.target[:, :2], uint8_to_normalized_float(input_frames[:, :2], dtype=torch.bfloat16))
    # ... and the rest of the chunk repeats the last conditional frame (:2188-2195).
    assert torch.equal(chunk.target[:, 2:], chunk.target[:, 1:2].expand(-1, 7, -1, -1))


def test_first_chunk_conditioning_is_capped_by_the_padded_input_length() -> None:
    # The original pads the input to max(total_frames, chunk_frames) before the loop (transfer.py:2062-2064) and caps the
    # conditional frames by that padded length (:2181). A chunk as long as the clip leaves the 5 real frames as the cap ...
    input_frames = _ramp(5, seed=3)
    inputs = _inputs(input_frames=input_frames)
    same_length = _items(inputs, geometry=control_chunks.chunk_geometry(5, 5, 1, 4), first=7)
    assert same_length.current_conditional_frames == 5
    assert torch.equal(same_length.target, uint8_to_normalized_float(input_frames, dtype=torch.bfloat16))
    # ... while a longer chunk sees the reflection-padded 9-frame input, so 7 conditional frames are taken from it.
    longer = _items(inputs, geometry=control_chunks.chunk_geometry(5, 9, 1, 4), first=7)
    assert longer.current_conditional_frames == 7
    padded = pad_temporal_frames(input_frames, 9)
    assert torch.equal(longer.target[:, :7], uint8_to_normalized_float(padded[:, :7], dtype=torch.bfloat16))
    assert torch.equal(longer.target[:, 7:], longer.target[:, 6:7].expand(-1, 2, -1, -1))


def test_a_later_chunk_slices_the_controls_and_conditions_on_the_previous_output() -> None:
    # transfer.py:2159-2160, :2196-2207 (the chunk loop's later chunks; T3 drives them).
    inputs = _inputs(total_frames=15)
    geometry = control_chunks.chunk_geometry(15, 9, 3, 4)
    assert (geometry.chunk_frames, geometry.num_chunks, geometry.stride) == (9, 2, 6)
    previous = torch.linspace(-1, 1, 3 * 9 * 16 * 16).reshape(1, 3, 9, 16, 16)
    chunk = control_chunks.chunk_items(
        inputs,
        chunk_id=1,
        geometry=geometry,
        num_first_chunk_conditional_frames=0,
        num_conditional_frames=3,
        previous_output=previous,
    )
    assert (chunk.start_frame, chunk.end_frame) == (6, 15)
    for control, frames in zip(chunk.controls, inputs.hints.values(), strict=True):
        assert torch.equal(control, uint8_to_normalized_float(frames[:, 6:15]))
    assert chunk.current_conditional_frames == 3
    assert torch.equal(chunk.target[:, :3], previous[0, :, -3:].to(torch.bfloat16))
    assert torch.equal(chunk.target[:, 3:], chunk.target[:, 2:3].expand(-1, 6, -1, -1))
    # Without a previous output a later chunk has no target prefix (transfer.py:2196).
    bare = control_chunks.chunk_items(
        inputs,
        chunk_id=1,
        geometry=geometry,
        num_first_chunk_conditional_frames=0,
        num_conditional_frames=3,
        previous_output=None,
    )
    assert bare.current_conditional_frames == 0 and not bare.target.any()


@pytest.mark.parametrize("share", [None, True, False], ids=["unset", "true", "false"])
def test_control_request_for_chunk_shape(share: bool | None) -> None:
    inputs = _inputs()
    geometry = control_chunks.chunk_geometry(5, 9, 1, 4)
    sample = _Sample(share_vision_temporal_positions=share, control_guidance=2.5, control_guidance_interval=(0.1, 0.9))
    request = control_chunks.control_request_for_chunk(
        inputs,
        _items(inputs, geometry=geometry, first=0),
        sample=sample,
        temporal_compression_factor=4,
    )
    assert set(request) == _REQUEST_KEYS
    assert request["weights"] == [0.3, 0.7]
    assert request["share_vision_temporal_positions"] is (True if share is None else share)
    assert request["control_guidance"] == 2.5 and request["control_guidance_interval"] == [0.1, 0.9]
    assert request["condition_frame_indexes"] == []
    assert len(request["items"]) == 2 and request["target"].shape == (3, 9, 16, 16)


def test_control_request_condition_indexes_and_default_interval() -> None:
    inputs = _inputs(input_frames=_ramp(5, seed=3))
    geometry = control_chunks.chunk_geometry(5, 9, 1, 4)
    chunk = _items(inputs, geometry=geometry, first=2)
    request = control_chunks.control_request_for_chunk(inputs, chunk, sample=_Sample(), temporal_compression_factor=4)
    # transfer.py:876-879: list(range((n - 1) // tcf + 1)) -- 2 conditional frames at tcf 4 condition latent frame 0.
    assert request["condition_frame_indexes"] == [0]
    assert request["control_guidance"] == 1.0 and request["control_guidance_interval"] is None
    assert request["share_vision_temporal_positions"] is True
    # 5 conditional frames at tcf 4 reach latent frame 1.
    five = control_chunks.chunk_items(
        inputs,
        chunk_id=0,
        geometry=control_chunks.chunk_geometry(5, 5, 1, 4),
        num_first_chunk_conditional_frames=5,
        num_conditional_frames=1,
        previous_output=None,
    )
    assert five.current_conditional_frames == 5
    request = control_chunks.control_request_for_chunk(inputs, five, sample=_Sample(), temporal_compression_factor=4)
    assert request["condition_frame_indexes"] == [0, 1]


def test_transfer_prompt_args() -> None:
    sample = _Sample(prompt="A red cube on a table.", num_frames=17, fps=24, autoregressive=True)
    args = control_chunks.transfer_prompt_args(sample, chunk_frames=93, output_fps=12.4)
    # transfer.py:2111-2120: the chunk's frame count, the rounded output rate and a non-autoregressive prompt; the request is
    # untouched.
    assert (args.num_frames, args.fps, args.autoregressive) == (93, 12, False)
    assert args.prompt == "A red cube on a table."
    assert (sample.num_frames, sample.fps, sample.autoregressive) == (17, 24, True)


def test_direct_resize_chunks_normalise_in_float32_before_the_bf16_cast() -> None:
    # transfer.py:2167-2168 (controls) and :2183-2186 (the first-chunk input prefix): the direct_resize arm keeps the
    # fractional float32 depth through the normalisation and casts after; the input prefix is normalised as float32
    depth = torch.rand(3, 5, 16, 16) * 255.0  # a directly resized depth control: float32 in [0, 255]
    input_frames = _ramp(5, seed=3)
    inputs = TransferSampleInputs(
        hints={TransferHintKey.DEPTH: depth},
        weights={TransferHintKey.DEPTH: 1.0},
        input_frames=input_frames,
        input_fps=12.0,
        output_fps=12.0,
        original_hw=(48, 64),
        aspect_ratio="4,3",
        height=16,
        width=16,
        total_frames=5,
        geometry=TransferGeometry((48, 64), (16, 16), "4,3", 0.0),
    )
    geometry = control_chunks.chunk_geometry(5, 5, 1, 4)
    chunk = control_chunks.chunk_items(
        inputs,
        chunk_id=0,
        geometry=geometry,
        num_first_chunk_conditional_frames=2,
        num_conditional_frames=1,
        previous_output=None,
    )
    (control,) = chunk.controls
    assert control.dtype == torch.bfloat16
    assert torch.equal(control, (depth.float() / 127.5 - 1.0).to(torch.bfloat16))
    # the centre-crop arithmetic (bf16 cast first) differs for fractional pixels: the two arms are distinct on purpose
    assert not torch.equal(control, uint8_to_normalized_float(depth))
    expected_prefix = uint8_to_normalized_float(input_frames[:, :2], dtype=torch.float32).to(torch.bfloat16)
    assert torch.equal(chunk.target[:, :2], expected_prefix)
    assert chunk.current_conditional_frames == 2
