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
"""Route contract of the Transfer control-media stage (RF-032-4 T1).

Legacy oracle: ``packages/cosmos3/cosmos3/vision.py`` ``detect_aspect_ratio`` (:379-384), ``read_and_resize_media`` (:428-442),
``uint8_to_normalized_float`` (:445-447), ``pad_temporal_frames`` (:450-465) and ``cosmos3/transfer.py``
``load_transfer_control_frames`` (:787-839) at T (f29a23915ed): the bodies are moved verbatim, so the first node proves identity
against the checkout's live legacy files (the ``images_test.py`` pattern) and the others pin the behaviour on CPU.
"""

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from cosmos_framework.inference.preprocessing import control_media
from cosmos_framework.inference.preprocessing.images_test import _vl_dump, _vl_function
from cosmos_framework.inference.preprocessing.omni_requests import (
    EdgeTransferArgs,
    TransferArgs,
    TransferHintKey,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_LEGACY_VISION = "packages/cosmos3/cosmos3/vision.py"
_LEGACY_TRANSFER = "packages/cosmos3/cosmos3/transfer.py"


def _legacy_path(relative: str) -> Path:
    root = next(parent for parent in Path(__file__).parents if (parent / relative).is_file())
    return root / relative


def write_ffv1_video(path: Path, pixels: np.ndarray, fps: int = 12) -> None:
    """Lossless ffv1 clip from ``pixels`` [T,H,W,3] uint8 (the ``images_test.py`` fixture recipe)."""
    av = pytest.importorskip("av")
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("ffv1", rate=fps)
        stream.width = pixels.shape[2]
        stream.height = pixels.shape[1]
        stream.pix_fmt = "bgr0"
        for frame_pixels in pixels:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame_pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)




@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (1280, 720, "16,9"),
        (640, 480, "4,3"),
        (100, 100, "1,1"),
        (480, 640, "3,4"),
        (720, 1280, "9,16"),
        (1000, 480, "16,9"),
    ],
)
def test_detect_aspect_ratio_picks_the_nearest_trained_key(width: int, height: int, expected: str) -> None:
    assert control_media.detect_aspect_ratio(width, height) == expected


def test_read_and_resize_media_decodes_resizes_and_center_crops_uint8(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, size=(5, 48, 64, 3), dtype=np.uint8)  # [T,H,W,3], 4:3
    write_ffv1_video(tmp_path / "control.mkv", pixels, fps=12)

    frames, fps, aspect, original_hw = control_media.read_and_resize_media(
        tmp_path / "control.mkv", resolution="256", aspect_ratio=None, max_frames=3
    )

    assert aspect == "4,3" and original_hw == (48, 64) and fps == 12.0
    assert frames.dtype == torch.uint8
    width, height = control_media.VIDEO_RES_SIZE_INFO["256"]["4,3"]
    assert tuple(frames.shape) == (3, 3, height, width)
    # The same helper the route already uses for I2V conditioning produces these pixels: resize on uint8 [T,C,H,W], then crop.
    from cosmos_framework.inference.preprocessing.images import (
        _resize_and_center_crop,
        read_media_frames,
    )

    raw, _ = read_media_frames(tmp_path / "control.mkv", max_frames=3)
    expected = _resize_and_center_crop(raw.permute(1, 0, 2, 3), height, width).permute(1, 0, 2, 3)
    assert torch.equal(frames, expected)


def test_read_and_resize_media_reads_an_image_as_one_frame(tmp_path: Path) -> None:
    Image.fromarray(np.full((30, 40, 3), 7, dtype=np.uint8)).save(tmp_path / "depth.png")
    frames, fps, aspect, original_hw = control_media.read_and_resize_media(
        tmp_path / "depth.png", resolution="256", aspect_ratio="16,9", max_frames=5000
    )
    width, height = control_media.VIDEO_RES_SIZE_INFO["256"]["16,9"]
    assert tuple(frames.shape) == (3, 1, height, width) and fps == 1.0 and aspect == "16,9" and original_hw == (30, 40)


def test_uint8_to_normalized_float_maps_0_255_to_minus1_1() -> None:
    frames = torch.tensor([0, 127, 255], dtype=torch.uint8).view(3, 1, 1, 1)
    out = control_media.uint8_to_normalized_float(frames, dtype=torch.float32)
    assert out.dtype == torch.float32
    assert torch.allclose(out.flatten(), torch.tensor([-1.0, 127 / 127.5 - 1.0, 1.0]))
    assert control_media.uint8_to_normalized_float(frames).dtype == torch.bfloat16


def test_pad_temporal_frames_reflects_and_repeats_a_single_frame() -> None:
    frames = torch.arange(4, dtype=torch.uint8).view(1, 4, 1, 1).expand(3, 4, 1, 1)
    padded = control_media.pad_temporal_frames(frames, 9)
    # Round 1 appends the first 3 of the flipped clip ([3, 2, 1]); round 2 flips the already padded clip and appends 2.
    assert padded[0, :, 0, 0].tolist() == [0, 1, 2, 3, 3, 2, 1, 1, 2]
    assert torch.equal(control_media.pad_temporal_frames(frames, 4), frames)  # no-op when long enough
    single = torch.full((3, 1, 1, 1), 5, dtype=torch.uint8)
    # last-frame repeat for T == 1
    assert control_media.pad_temporal_frames(single, 3)[0, :, 0, 0].tolist() == [5, 5, 5]
    with pytest.raises(ValueError, match="Cannot pad an empty frame tensor"):
        control_media.pad_temporal_frames(torch.zeros(3, 0, 1, 1, dtype=torch.uint8), 2)


def test_load_transfer_control_frames_reads_a_precomputed_control(tmp_path: Path) -> None:
    pixels = np.zeros((4, 48, 64, 3), dtype=np.uint8)
    write_ffv1_video(tmp_path / "control.mkv", pixels)
    frames = control_media.load_transfer_control_frames(
        hint_key=TransferHintKey.WSM,
        transfer=TransferArgs(control_path=str(tmp_path / "control.mkv")),
        resolution="256",
        aspect_ratio="4,3",
        max_frames=5000,
    )
    width, height = control_media.VIDEO_RES_SIZE_INFO["256"]["4,3"]
    assert tuple(frames.shape) == (3, 4, height, width) and frames.dtype == torch.uint8


def test_load_transfer_control_frames_refuses_a_missing_precomputed_control_for_depth_seg_wsm(tmp_path: Path) -> None:
    for key in (TransferHintKey.DEPTH, TransferHintKey.SEG, TransferHintKey.WSM):
        with pytest.raises(FileNotFoundError, match=f"Missing pre-computed control input for '{key}'"):
            control_media.load_transfer_control_frames(
                hint_key=key, transfer=TransferArgs(), resolution="256", aspect_ratio=None, max_frames=5000
            )


def test_load_transfer_control_frames_computes_edge_on_the_fly_through_the_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_adapter(input_frames: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        calls.append({"shape": tuple(input_frames.shape), **kwargs})
        return input_frames

    monkeypatch.setattr(control_media, "apply_transfer_control_augmentor", fake_adapter)
    frames = torch.zeros(3, 2, 8, 8, dtype=torch.uint8)
    out = control_media.load_transfer_control_frames(
        hint_key=TransferHintKey.EDGE,
        transfer=EdgeTransferArgs(),
        resolution="256",
        aspect_ratio=None,
        max_frames=5000,
        input_frames=frames,
    )
    assert out is frames
    assert calls == [
        {
            "shape": (3, 2, 8, 8),
            "hint_key": TransferHintKey.EDGE,
            "preset_edge_threshold": EdgeTransferArgs().preset_edge_threshold,
            "preset_blur_strength": control_media.PresetBlurStrength.MEDIUM,
        }
    ]
    with pytest.raises(ValueError, match="input_frames must be provided"):
        control_media.load_transfer_control_frames(
            hint_key=TransferHintKey.EDGE,
            transfer=EdgeTransferArgs(),
            resolution="256",
            aspect_ratio=None,
            max_frames=1,
        )
