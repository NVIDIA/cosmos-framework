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

"""Original editing source loaders exercised with a fake TorchCodec helper module and PIL images."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

# editing.py imports images.load_conditioning_image (torchvision); the CPU-only test venv does not install it.
pytest.importorskip("torchvision")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from cosmos_framework.data.generator.processors.image_resize import (  # noqa: E402
    DEFAULT_MAX_PIXELS,
    DEFAULT_PADDING_CONSTANT,
    get_max_pixels_resized_size,
)
from cosmos_framework.data.reasoner.processors import qwen3_vl  # noqa: E402
from cosmos_framework.inference.preprocessing import editing, images  # noqa: E402

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_LEGACY_VISION = "packages/cosmos3/cosmos3/vision.py"
_LEGACY_TEXT_TOKENIZER = "projects/cosmos3/cosmos3/datasets/augmentors/text_tokenizer.py"
_LEGACY_QWEN3_VL_UTILS = "projects/cosmos3/cosmos3/models/reasoner/qwen3_vl/utils.py"
_CODEC_MODULE = "cosmos_framework.data.decoders.torchcodec_video"
_VIDEO_EDITING_MAX_PIXELS, _VIDEO_EDITING_PADDING = 512 * 512, 16  # the request layer's video_editing defaults


def _repo_root() -> Path:
    return next(parent for parent in Path(__file__).parents if (parent / _LEGACY_VISION).is_file())


def _gradient_image(width: int, height: int) -> Image.Image:
    """An RGB image whose channels encode column, row and their sum (distinct pixels, exact uint8)."""
    columns = np.arange(width, dtype=np.int64)[None, :].repeat(height, axis=0)
    rows = np.arange(height, dtype=np.int64)[:, None].repeat(width, axis=1)
    pixels = np.stack([columns % 256, rows % 256, (columns + rows) % 256], axis=-1).astype(np.uint8)  # [H,W,3]
    return Image.fromarray(pixels, mode="RGB")


def _normalized(pixels: np.ndarray) -> torch.Tensor:
    """The original normalization of HWC uint8 pixels into ``[3,1,H,W]`` in [-1, 1]."""
    return (torch.from_numpy(pixels).permute(2, 0, 1).float() / 127.5 - 1.0).unsqueeze(1)  # [3,1,H,W]


class _FakeCodec:
    """Stands in for ``cosmos_framework.data.decoders.torchcodec_video``: records the calls, serves constant frames.

    Frame ``i`` is filled with ``(37 * i) % 256`` so every decoded index is recognizable after resizing.
    """

    def __init__(self, num_frames: int, average_fps: float, width: int | None, height: int | None) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.metadata = SimpleNamespace(num_frames=num_frames, average_fps=average_fps, width=width, height=height)

    @staticmethod
    def frame_value(index: int) -> int:
        return (37 * index) % 256

    def probe_video(self, source: Path, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(("probe", Path(source), kwargs))
        return self.metadata

    def decode_frames_tchw_uint8(self, source: Path, indices: list[int], **kwargs: Any) -> tuple[torch.Tensor, Any]:
        self.calls.append(("decode", Path(source), list(indices), kwargs))
        height, width = int(self.metadata.height or 0), int(self.metadata.width or 0)
        frames = [torch.full((3, height, width), self.frame_value(index), dtype=torch.uint8) for index in indices]
        return torch.stack(frames), self.metadata  # [T,3,H,W]


@pytest.fixture
def fake_codec(monkeypatch: pytest.MonkeyPatch):
    """Install a fake decoder helper module under the name the moved body imports at call time."""

    def install(num_frames: int = 17, average_fps: float = 24.0, width: int = 320, height: int = 192) -> _FakeCodec:
        codec = _FakeCodec(num_frames, average_fps, width, height)
        module = ModuleType(_CODEC_MODULE)
        module.probe_video = codec.probe_video  # type: ignore[attr-defined]
        module.decode_frames_tchw_uint8 = codec.decode_frames_tchw_uint8  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, _CODEC_MODULE, module)
        return codec

    return install


def _expected_video_frames(values: list[int], height: int, width: int) -> torch.Tensor:
    """Constant frames through the original ``/ 127.5 - 1.0`` normalization and BF16 cast, ``[3,T,H,W]``."""
    planes = [torch.full((3, height, width), float(value)) / 127.5 - 1.0 for value in values]  # T x [3,H,W]
    return torch.stack(planes, dim=1).to(torch.bfloat16)  # [3,T,H,W]


# ---- video editing source ---------------------------------------------------------------------------


def test_load_video_editing_source_takes_aligned_frames_and_keeps_a_source_within_budget(fake_codec, tmp_path):
    codec = fake_codec(num_frames=17, average_fps=24.0, width=320, height=192)
    video_path = tmp_path / "source.mp4"

    frames = editing.load_video_editing_source(
        video_path,
        target_fps=16,
        max_num_frames=81,
        max_pixels=_VIDEO_EDITING_MAX_PIXELS,
        padding_constant=_VIDEO_EDITING_PADDING,
    )  # [3,T,H,W]

    # floor(17 / 24 * 16) = 11 available frames -> the largest 4N+1 count is 9; indices round(1.5 * i)
    # with Python's round-half-to-even (1.5 -> 2, 4.5 -> 4, 7.5 -> 8, 10.5 -> 10).
    expected_indices = [0, 2, 3, 4, 6, 8, 9, 10, 12]
    assert codec.calls == [
        ("probe", video_path, {"device": "cpu", "include_dimensions": True}),
        ("decode", video_path, expected_indices, {"num_threads": 4, "device": "cpu"}),
    ]
    assert frames.shape == (3, 9, 192, 320)  # 320x192 is within 512*512 / 16: no resize
    assert frames.dtype == torch.bfloat16
    expected = _expected_video_frames([_FakeCodec.frame_value(i) for i in expected_indices], 192, 320)
    assert torch.equal(frames, expected)
    assert frames.min() >= -1.0 and frames.max() <= 1.0


def test_load_video_editing_source_resizes_to_the_max_pixels_budget(fake_codec, tmp_path):
    # Same-rate 5-frame source: available = floor(5 / 16 * 16) = 5 -> 5 frames at indices 0..4 (legacy
    # vision_test.py:209 shape case); 64x32 under a 32*32 / 16 budget becomes 32x16.
    codec = fake_codec(num_frames=5, average_fps=16.0, width=64, height=32)

    frames = editing.load_video_editing_source(
        tmp_path / "source.mp4", target_fps=16, max_num_frames=81, max_pixels=32 * 32, padding_constant=16
    )  # [3,T,H,W]

    assert codec.calls[1][2] == [0, 1, 2, 3, 4]
    assert get_max_pixels_resized_size(64, 32, max_pixels=32 * 32, padding_constant=16) == (32, 16)
    assert frames.shape == (3, 5, 16, 32)
    assert frames.dtype == torch.bfloat16
    # Bilinear resize of a constant frame is that constant: the values are the exact normalization.
    assert torch.equal(frames, _expected_video_frames([_FakeCodec.frame_value(i) for i in range(5)], 16, 32))


def test_load_video_editing_source_caps_the_frame_count_at_max_num_frames(fake_codec, tmp_path):
    codec = fake_codec(num_frames=17, average_fps=24.0)

    frames = editing.load_video_editing_source(
        tmp_path / "source.mp4",
        target_fps=16,
        max_num_frames=5,
        max_pixels=_VIDEO_EDITING_MAX_PIXELS,
        padding_constant=16,
    )  # [3,T,H,W]

    assert codec.calls[1][2] == [0, 2, 3, 4, 6]
    assert frames.shape == (3, 5, 192, 320)


@pytest.mark.parametrize(
    ("metadata", "max_num_frames", "message"),
    [
        ({"num_frames": 0}, 81, "Decoded zero frames"),
        ({"average_fps": 0.0}, 81, "FPS must be positive"),
        ({"width": None}, 81, "Unable to determine video dimensions"),
        ({"height": None}, 81, "Unable to determine video dimensions"),
        ({}, 0, "no usable frames"),
    ],
)
def test_load_video_editing_source_rejects_unusable_sources(fake_codec, tmp_path, metadata, max_num_frames, message):
    fake_codec(**{"num_frames": 17, "average_fps": 24.0, "width": 320, "height": 192, **metadata})

    with pytest.raises(ValueError, match=message):
        editing.load_video_editing_source(
            tmp_path / "source.mp4",
            target_fps=16,
            max_num_frames=max_num_frames,
            max_pixels=_VIDEO_EDITING_MAX_PIXELS,
            padding_constant=16,
        )


def test_decoder_import_stays_lazy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # As in the original, the TorchCodec helpers are imported inside load_video_editing_source only: the module
    # imports without torchcodec and the failure surfaces at the first video editing request.
    assert not hasattr(editing, "probe_video") and not hasattr(editing, "decode_frames_tchw_uint8")
    monkeypatch.setitem(sys.modules, _CODEC_MODULE, None)  # an import of this name now fails deterministically

    with pytest.raises(ImportError):
        editing.load_video_editing_source(
            tmp_path / "source.mp4", target_fps=16, max_num_frames=81, max_pixels=512 * 512, padding_constant=16
        )


# ---- frame alignment helpers ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("available_frames", "max_num_frames", "expected"),
    [(11, 81, 9), (0, 81, 0), (11, 0, 0), (11, 5, 5)],
)
def test_valid_video_frame_count_is_the_largest_4n_plus_1_within_both_limits(
    available_frames: int, max_num_frames: int, expected: int
) -> None:
    assert editing.valid_video_frame_count(available_frames, max_num_frames) == expected


def test_aligned_frame_indices_maps_the_target_timeline_to_nearest_source_frames() -> None:
    metadata = SimpleNamespace(num_frames=17, average_fps=24.0)

    assert editing.aligned_frame_indices(metadata, target_fps=16, num_frames=9) == [0, 2, 3, 4, 6, 8, 9, 10, 12]
    assert editing.aligned_frame_indices(metadata, target_fps=24, num_frames=5) == [0, 1, 2, 3, 4]
    # Indices are clamped to the last source frame.
    assert editing.aligned_frame_indices(SimpleNamespace(num_frames=3, average_fps=24.0), 8, 3) == [0, 2, 2]


@pytest.mark.parametrize(("target_fps", "average_fps"), [(0, 24.0), (16, 0.0)])
def test_aligned_frame_indices_rejects_non_positive_rates(target_fps: float, average_fps: float) -> None:
    with pytest.raises(ValueError, match="FPS values must be positive"):
        editing.aligned_frame_indices(SimpleNamespace(num_frames=17, average_fps=average_fps), target_fps, 3)


# ---- image editing source ---------------------------------------------------------------------------


def test_pil_to_conditioning_frames_normalizes_and_returns_height_then_width() -> None:
    image = _gradient_image(6, 4)

    frames, h, w = editing.pil_to_conditioning_frames(image)  # [3,1,H,W]

    assert (h, w) == (4, 6)
    assert frames.shape == (3, 1, 4, 6)
    assert frames.dtype == torch.float32
    assert torch.equal(frames, _normalized(np.array(image)))


@pytest.mark.parametrize(
    ("size", "expected_size"),
    [((1920, 1080), (1344, 768)), ((320, 192), (320, 192))],
)
def test_load_image_edit_source_resizes_to_the_default_max_pixels_budget(
    tmp_path: Path, size: tuple[int, int], expected_size: tuple[int, int]
) -> None:
    image_path = tmp_path / "source.png"
    _gradient_image(*size).save(image_path)

    frames, h, w = editing.load_image_edit_source(
        image_path, max_pixels=DEFAULT_MAX_PIXELS, padding_constant=DEFAULT_PADDING_CONSTANT, vision_size=None
    )  # [3,1,H,W]

    assert (DEFAULT_MAX_PIXELS, DEFAULT_PADDING_CONSTANT) == (1024 * 1024, 32)
    assert (w, h) == expected_size
    assert frames.shape == (3, 1, h, w)
    assert frames.dtype == torch.float32
    assert frames.min() >= -1.0 and frames.max() <= 1.0
    if expected_size == size:
        # Within budget: resize_pil_image returns a copy, so the values are the exact normalization.
        assert torch.equal(frames, _normalized(np.array(_gradient_image(*size))))


def test_load_image_edit_source_honours_the_video_editing_budget(tmp_path: Path) -> None:
    image_path = tmp_path / "source.png"
    _gradient_image(640, 480).save(image_path)

    frames, h, w = editing.load_image_edit_source(
        image_path, max_pixels=_VIDEO_EDITING_MAX_PIXELS, padding_constant=_VIDEO_EDITING_PADDING, vision_size=None
    )  # [3,1,H,W]

    assert get_max_pixels_resized_size(640, 480, _VIDEO_EDITING_MAX_PIXELS, _VIDEO_EDITING_PADDING) == (576, 432)
    assert (w, h) == (576, 432)
    assert frames.shape == (3, 1, 432, 576)


def test_load_image_edit_source_with_a_vision_size_uses_the_bucket_crop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image_path = tmp_path / "source.png"
    _gradient_image(64, 48).save(image_path)
    calls: list[tuple[Any, ...]] = []
    original = editing.load_conditioning_image

    def recording(path: Path, target_h: int, target_w: int) -> torch.Tensor:
        calls.append((path, target_h, target_w))
        return original(path, target_h, target_w)

    monkeypatch.setattr(editing, "load_conditioning_image", recording)

    frames, h, w = editing.load_image_edit_source(
        image_path, max_pixels=DEFAULT_MAX_PIXELS, padding_constant=DEFAULT_PADDING_CONSTANT, vision_size=(32, 16)
    )  # [3,1,H,W]

    assert calls == [(image_path, 16, 32)]  # vision_size is (w, h); the loader takes target_h, target_w
    assert (h, w) == (16, 32)
    assert frames.shape == (3, 1, 16, 32)
    assert torch.equal(frames, images.load_conditioning_image(image_path, 16, 32))


# ---- system prompts ---------------------------------------------------------------------------------


@pytest.mark.parametrize("system_prompt", [None, "", "  Preserve this prompt exactly.  "])
def test_resolve_image_edit_system_prompt_uses_the_three_state_contract(system_prompt: str | None) -> None:
    resolved = editing.resolve_image_edit_system_prompt(system_prompt)

    if system_prompt is None:
        assert resolved == editing.SYSTEM_PROMPT_IMAGE_EDITING
    elif system_prompt == "":
        assert resolved is None  # the original omits the system_prompt key
    else:
        assert resolved == system_prompt


def _module_constant(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text())
    node = next(
        item
        for item in tree.body
        if isinstance(item, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in item.targets)
    )
    return ast.literal_eval(node.value)


# compares against the legacy source tree, which the release does not carry
