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

"""Route contract of the Transfer chunk loop (RF-032-4 T3) against the original ``generate_transfer_sample`` loop
(``cosmos3/transfer.py:2158-2322`` at T f29a23915ed): one ``generate`` call per chunk with ``seed + chunk_id`` and the chunk's
own control entry, the previous decode carried into the next chunk's conditioning prefix, the emitted frames trimmed to the control
length, the control clips concatenated alongside, and the control / input panels in front of the saved clip."""

from __future__ import annotations

from typing import Any

import pydantic
import pytest
import torch

from cosmos_framework.inference.pipelines import transfer_chunking
from cosmos_framework.inference.preprocessing import control_chunks
from cosmos_framework.inference.preprocessing.control_media import uint8_to_normalized_float
from cosmos_framework.inference.preprocessing.control_requests import TransferSampleInputs
from cosmos_framework.inference.preprocessing.omni_requests import TransferHintKey

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

TCF = 4
SEED = 7


class _Sample(pydantic.BaseModel):
    """The OmniSampleArgs fields the loop and the chunk helpers read."""

    num_first_chunk_conditional_frames: int = 0
    num_conditional_frames: int = 1
    show_control_condition: bool = False
    show_input: bool = False
    share_vision_temporal_positions: bool | None = None
    control_guidance: float = 1.0
    control_guidance_interval: tuple[float, float] | None = None


def _ramp(frames: int, *, seed: int) -> torch.Tensor:
    """A deterministic uint8 [3,frames,16,16] clip whose every frame differs."""
    values = (torch.arange(3 * frames * 16 * 16, dtype=torch.int64) * 7 + seed * 31) % 256
    return values.to(torch.uint8).reshape(3, frames, 16, 16)


def _inputs(total_frames: int, *, input_frames: torch.Tensor | None = None) -> TransferSampleInputs:
    return TransferSampleInputs(
        hints={TransferHintKey.EDGE: _ramp(total_frames, seed=1), TransferHintKey.SEG: _ramp(total_frames, seed=2)},
        weights={TransferHintKey.EDGE: 3.0, TransferHintKey.SEG: 7.0},
        input_frames=input_frames,
        input_fps=12.0,
        output_fps=12.0,
        original_hw=(16, 16),
        aspect_ratio="1,1",
        height=16,
        width=16,
        total_frames=total_frames,
    )


class _Generate:
    """Records every call; decodes chunk k as the constant ``values[k]`` (out of range on purpose: the loop clamps)."""

    def __init__(self, values: list[float]) -> None:
        self.values = values
        self.calls: list[dict[str, Any]] = []

    def __call__(self, prompts: list[str], **options: Any) -> list[torch.Tensor]:
        index = len(self.calls)
        self.calls.append({"prompts": prompts, **options})
        shape = (1, 3, options["num_frames"], options["height"], options["width"])
        return [torch.full(shape, self.values[index], dtype=torch.float32)]


def _run(
    inputs: TransferSampleInputs,
    *,
    per_chunk: int,
    sample: _Sample | None = None,
    values: list[float] | None = None,
    callback: Any = None,
    seed: int = SEED,
) -> tuple[_Generate, control_chunks.ChunkGeometry, transfer_chunking.TransferChunkOutput]:
    sample = sample or _Sample()
    geometry = control_chunks.chunk_geometry(inputs.total_frames, per_chunk, sample.num_conditional_frames, TCF)
    generate = _Generate(values or [0.25 * (k + 1) for k in range(geometry.num_chunks)])
    options = {
        "num_frames": geometry.chunk_frames,
        "height": 16,
        "width": 16,
        "fps": 12.0,
        "seed": [seed],
        "control": ["chunk-0"],
    }
    result = transfer_chunking.generate_transfer_chunks(
        generate,
        ["prompt"],
        options,
        inputs=inputs,
        geometry=geometry,
        sample=sample,  # type: ignore[arg-type]
        temporal_compression_factor=TCF,
        seed=seed,
        on_output_video_chunk=callback,
    )
    return generate, geometry, result


def _expected_entry(
    inputs: TransferSampleInputs,
    geometry: control_chunks.ChunkGeometry,
    k: int,
    prev: torch.Tensor | None,
    sample: _Sample,
):
    chunk = control_chunks.chunk_items(
        inputs,
        chunk_id=k,
        geometry=geometry,
        num_first_chunk_conditional_frames=sample.num_first_chunk_conditional_frames,
        num_conditional_frames=sample.num_conditional_frames,
        previous_output=prev,
    )
    return control_chunks.control_request_for_chunk(inputs, chunk, sample=sample, temporal_compression_factor=TCF)  # type: ignore[arg-type]


def _same_entry(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    assert set(actual) == set(expected)
    for key, value in expected.items():
        if key in ("items",):
            assert all(torch.equal(a, e) for a, e in zip(actual[key], value)) and len(actual[key]) == len(value)
        elif key == "target":
            assert torch.equal(actual[key], value)
        else:
            assert actual[key] == value


def test_a_single_chunk_request_is_one_call_with_the_chunk_zero_entry() -> None:
    inputs = _inputs(5)
    generate, geometry, result = _run(inputs, per_chunk=5, values=[3.0])
    assert geometry.num_chunks == 1 and len(generate.calls) == 1
    (call,) = generate.calls
    assert call["seed"] == [SEED] and call["num_frames"] == 5 and call["prompts"] == ["prompt"]
    _same_entry(call["control"][0], _expected_entry(inputs, geometry, 0, None, _Sample()))
    # transfer.py:2273: the decode clamped to the decoder range, on the CPU
    assert result.output_video.device.type == "cpu" and torch.all(result.output_video == 1.0)
    assert tuple(result.output_video.shape) == (1, 3, 5, 16, 16)
    for hint_key, control in result.control_videos.items():
        assert torch.equal(control, uint8_to_normalized_float(inputs.hints[hint_key]).unsqueeze(0))


def test_two_full_chunks_carry_the_previous_decode_into_the_conditioning_prefix() -> None:
    inputs = _inputs(9)
    generate, geometry, result = _run(inputs, per_chunk=5)  # chunk_frames 5, stride 4 -> 2 chunks
    assert (geometry.chunk_frames, geometry.stride, geometry.num_chunks) == (5, 4, 2)
    first, second = generate.calls
    # :2257 seed + chunk_id; only seed and control change between the calls (D-T3-5)
    assert first["seed"] == [SEED] and second["seed"] == [SEED + 1]
    assert {k: v for k, v in first.items() if k not in ("seed", "control")} == {
        k: v for k, v in second.items() if k not in ("seed", "control")
    }
    prev = torch.full((1, 3, 5, 16, 16), 0.25)  # chunk 0's (clamped) decode
    _same_entry(first["control"][0], _expected_entry(inputs, geometry, 0, None, _Sample()))
    _same_entry(second["control"][0], _expected_entry(inputs, geometry, 1, prev, _Sample()))
    # :2196-2199: the prefix is the previous decode's last frame, cast to the control dtype
    target = second["control"][0]["target"]
    assert torch.all(target[:, :1] == torch.tensor(0.25, dtype=torch.bfloat16)) and second["control"][0][
        "condition_frame_indexes"
    ] == [0]
    # :2275-2278, :2311: chunk 0 whole, chunk 1 without its conditioning frame -> 5 + 4 = 9 frames
    assert tuple(result.output_video.shape) == (1, 3, 9, 16, 16)
    assert torch.all(result.output_video[:, :, :5] == 0.25) and torch.all(result.output_video[:, :, 5:] == 0.5)
    # :2280-2290, :2312-2315: the control clips line up with the output frames 0..8
    for hint_key, control in result.control_videos.items():
        assert torch.equal(control, uint8_to_normalized_float(inputs.hints[hint_key]).unsqueeze(0))


def test_the_short_tail_chunk_is_padded_for_the_model_and_trimmed_on_emission() -> None:
    inputs = _inputs(7)
    generate, geometry, result = _run(inputs, per_chunk=5)  # frames 4..6 land in a padded second chunk
    assert geometry.num_chunks == 2 and [call["num_frames"] for call in generate.calls] == [5, 5]
    (item, _) = generate.calls[1]["control"][0]["items"]
    assert tuple(item.shape) == (3, 5, 16, 16)  # the model always sees chunk_frames
    # :2276-2277: remaining_frame_count = 7 - 5 = 2 frames of the second chunk after its conditioning frame
    assert tuple(result.output_video.shape) == (1, 3, 7, 16, 16)
    assert torch.all(result.output_video[:, :, 5:] == 0.5)
    for hint_key, control in result.control_videos.items():
        assert torch.equal(control, uint8_to_normalized_float(inputs.hints[hint_key]).unsqueeze(0))


def test_first_chunk_conditioning_comes_from_the_input_clip() -> None:
    input_frames = _ramp(9, seed=3)
    inputs = _inputs(9, input_frames=input_frames)
    sample = _Sample(num_first_chunk_conditional_frames=1)
    generate, geometry, result = _run(inputs, per_chunk=5, sample=sample)
    first, second = generate.calls
    # :2179-2195: the first chunk's prefix is the input's first frame (bf16), later chunks condition on the decode
    expected_prefix = uint8_to_normalized_float(input_frames[:, :1], dtype=torch.bfloat16)
    assert torch.equal(first["control"][0]["target"][:, :1], expected_prefix)
    assert first["control"][0]["condition_frame_indexes"] == [0]
    assert torch.all(second["control"][0]["target"][:, :1] == torch.tensor(0.25, dtype=torch.bfloat16))
    assert tuple(result.output_video.shape) == (1, 3, 9, 16, 16)


def test_panels_and_the_streaming_callback_follow_the_original_layout() -> None:
    input_frames = _ramp(9, seed=3)
    inputs = _inputs(9, input_frames=input_frames)
    sample = _Sample(show_control_condition=True, show_input=True)
    chunks: list[torch.Tensor] = []
    _, _, result = _run(inputs, per_chunk=5, sample=sample, callback=chunks.append)
    # :2317-2322: [input | edge | seg | output] along the width, the input as fp32 (x / 127.5 - 1)
    assert tuple(result.output_video.shape) == (1, 3, 9, 16, 64)
    expected_input = uint8_to_normalized_float(input_frames, dtype=torch.float32).unsqueeze(0)
    assert torch.equal(result.output_video[..., :16], expected_input)
    assert torch.equal(
        result.output_video[..., 16:32],
        uint8_to_normalized_float(inputs.hints[TransferHintKey.EDGE]).unsqueeze(0).float(),
    )
    assert torch.equal(
        result.output_video[..., 32:48],
        uint8_to_normalized_float(inputs.hints[TransferHintKey.SEG]).unsqueeze(0).float(),
    )
    assert torch.all(result.output_video[:, :, :5, :, 48:] == 0.25) and torch.all(
        result.output_video[:, :, 5:, :, 48:] == 0.5
    )
    # :2296-2309: every emitted chunk reaches the callback with the same panels; the chunks tile the clip
    assert [tuple(chunk.shape) for chunk in chunks] == [(1, 3, 5, 16, 64), (1, 3, 4, 16, 64)]
    assert torch.equal(torch.cat(chunks, dim=2), result.output_video)


def test_the_executor_result_dict_shape_is_accepted_and_a_wrong_count_is_refused() -> None:
    inputs = _inputs(5)
    geometry = control_chunks.chunk_geometry(5, 5, 1, TCF)
    options = {"num_frames": 5, "height": 16, "width": 16, "seed": [SEED], "control": ["chunk-0"]}

    def as_dict(prompts: list[str], **options: Any) -> dict[str, list[torch.Tensor]]:
        return {"vision": [torch.zeros(1, 3, 5, 16, 16)]}

    result = transfer_chunking.generate_transfer_chunks(
        as_dict,
        ["p"],
        options,
        inputs=inputs,
        geometry=geometry,
        sample=_Sample(),
        temporal_compression_factor=TCF,
        seed=SEED,  # type: ignore[arg-type]
    )
    assert tuple(result.output_video.shape) == (1, 3, 5, 16, 16)

    def two_clips(prompts: list[str], **options: Any) -> list[torch.Tensor]:
        return [torch.zeros(1, 3, 5, 16, 16)] * 2

    with pytest.raises(ValueError, match="one decoded clip per chunk"):
        transfer_chunking.generate_transfer_chunks(
            two_clips,
            ["p"],
            options,
            inputs=inputs,
            geometry=geometry,
            sample=_Sample(),
            temporal_compression_factor=TCF,
            seed=SEED,  # type: ignore[arg-type]
        )


def test_transfer_chunk_seed_wraps_at_uint32_limit() -> None:
    generate, _, _ = _run(_inputs(9), per_chunk=5, seed=2**32 - 1)
    assert [call["seed"] for call in generate.calls] == [[2**32 - 1], [0]]
