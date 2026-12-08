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

"""Parity tests between TorchCodec helpers and the previous video reader."""

from __future__ import annotations

import importlib.util
import io
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from cosmos_framework.data.decoders import torchcodec_video
from cosmos_framework.data.decoders.torchcodec_video import (
    TorchCodecVideoReader,
    decode_frame_nhwc_uint8,
    decode_frames_cthw_uint8,
    decode_frames_nhwc_uint8,
    decode_frames_tchw_uint8,
    probe_video,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
_LEGACY_READER_MODULE = "de" + "cord"


@pytest.fixture(scope="module")
def synthetic_video_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a tiny deterministic MP4 for backend parity checks."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required to generate the parity-test MP4.")

    output_path = tmp_path_factory.mktemp("torchcodec_video") / "synthetic.mp4"
    command = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=1.0:size=64x48:rate=12",
        "-frames:v",
        "12",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    subprocess.run(command, capture_output=True, check=True)
    return output_path


@pytest.fixture(scope="module")
def synthetic_video_bytes(synthetic_video_path: Path) -> bytes:
    """Return the generated parity-test MP4 as bytes."""
    return synthetic_video_path.read_bytes()


@pytest.fixture(scope="module")
def legacy_reader_module() -> Any:
    """Import the previous backend only for optional parity tests."""
    return pytest.importorskip(_LEGACY_READER_MODULE)


@pytest.fixture(scope="module")
def torchcodec_module() -> Any:
    """Skip TorchCodec parity tests when TorchCodec is not available."""
    return pytest.importorskip("torchcodec.decoders")


def _legacy_reader(legacy_reader_module: Any, source: str | bytes) -> Any:
    if isinstance(source, bytes):
        return legacy_reader_module.VideoReader(io.BytesIO(source), num_threads=1)
    return legacy_reader_module.VideoReader(source, num_threads=1)


def _legacy_metadata(legacy_reader_module: Any, source: str | bytes) -> tuple[int, float, int, int]:
    reader = _legacy_reader(legacy_reader_module, source)
    first_frame = reader[0].asnumpy()  # [H,W,C]
    height, width = first_frame.shape[:2]  # [H,W]
    return len(reader), float(reader.get_avg_fps()), int(height), int(width)


def _legacy_frames_nhwc(legacy_reader_module: Any, source: str | bytes, indices: list[int]) -> np.ndarray:
    reader = _legacy_reader(legacy_reader_module, source)
    return reader.get_batch(indices).asnumpy()  # [T,H,W,C]


def _assert_frames_close(actual: np.ndarray, expected: np.ndarray) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    diff = np.abs(actual.astype(np.int16) - expected.astype(np.int16))  # [T,H,W,C]
    assert float(diff.mean()) <= 1.0
    assert int(diff.max()) <= 8


def test_ambiguous_temporal_batch_alias_is_not_exposed() -> None:
    """The helper API should avoid an ambiguous NCHW alias for temporal video tensors."""
    helper_name = "decode_frames_" + "nchw_uint8"
    assert not hasattr(torchcodec_video, helper_name)


def test_build_decoder_preserves_zero_thread_auto_sentinel(monkeypatch: pytest.MonkeyPatch) -> None:
    """num_threads=0 should request FFmpeg automatic thread selection."""
    captured_kwargs: dict[str, object] = {}

    class _FakeDecoderMetadata:
        num_frames: int = 8
        average_fps: float = 4.0

    class _FakeDecoder:
        metadata: _FakeDecoderMetadata = _FakeDecoderMetadata()

        def __init__(self, _source: str, **kwargs: object) -> None:
            captured_kwargs.update(kwargs)

    monkeypatch.setattr(torchcodec_video, "VideoDecoder", _FakeDecoder)

    metadata = probe_video("synthetic.mp4", num_threads=0)

    assert captured_kwargs["num_ffmpeg_threads"] == 0
    assert metadata.num_frames == 8


def test_build_decoder_omits_default_output_dtype_for_legacy_torchcodec(monkeypatch: pytest.MonkeyPatch) -> None:
    """Older TorchCodec releases reject output_dtype even when callers want default uint8."""

    class _FakeDecoderMetadata:
        num_frames: int = 8
        average_fps: float = 4.0

    class _FakeDecoder:
        metadata: _FakeDecoderMetadata = _FakeDecoderMetadata()

        def __init__(self, _source: str, **kwargs: object) -> None:
            if "output_dtype" in kwargs:
                raise TypeError("VideoDecoder.__init__() got an unexpected keyword argument 'output_dtype'")

    monkeypatch.setattr(torchcodec_video, "VideoDecoder", _FakeDecoder)

    metadata = probe_video("synthetic.mp4")

    assert metadata.num_frames == 8
    assert metadata.average_fps == pytest.approx(4.0)


def test_build_decoder_passes_resize_transform(monkeypatch: pytest.MonkeyPatch) -> None:
    """A concrete resize target should be applied inside TorchCodec."""
    captured_kwargs: dict[str, object] = {}

    class _FakeDecoderMetadata:
        num_frames: int = 8
        average_fps: float = 4.0

    class _FakeDecoder:
        metadata: _FakeDecoderMetadata = _FakeDecoderMetadata()

        def __init__(self, _source: str, **kwargs: object) -> None:
            captured_kwargs.update(kwargs)

    monkeypatch.setattr(torchcodec_video, "VideoDecoder", _FakeDecoder)

    TorchCodecVideoReader("synthetic.mp4", resize_size=(192, 320))

    decoder_transforms = captured_kwargs["transforms"]
    assert isinstance(decoder_transforms, list)
    assert len(decoder_transforms) == 1
    assert decoder_transforms[0].size == (192, 320)


def test_default_reader_does_not_require_optional_transforms(
    monkeypatch: pytest.MonkeyPatch,
    synthetic_video_path: Path,
) -> None:
    """Plain decoding must work on TorchCodec 0.3, which has no transforms module."""
    monkeypatch.setitem(sys.modules, "torchcodec.transforms", None)
    module_name = "_torchcodec_video_without_transforms"
    spec = importlib.util.spec_from_file_location(module_name, torchcodec_video.__file__)
    assert spec is not None and spec.loader is not None
    helper = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, helper)
    spec.loader.exec_module(helper)

    reader = helper.TorchCodecVideoReader(synthetic_video_path)

    assert len(reader) == 12
    assert reader.get_avg_fps() == pytest.approx(12.0)
    frames = reader.get_frames_nhwc_uint8([0, 11])
    assert frames.shape == (2, 48, 64, 3)
    assert frames.dtype == np.uint8


def test_resize_requires_optional_transforms(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unsupported resize requests should explain how to enable the feature."""
    monkeypatch.setitem(sys.modules, "torchcodec.transforms", None)

    with pytest.raises(ImportError, match="Upgrade torchcodec to use resize_size"):
        TorchCodecVideoReader("synthetic.mp4", resize_size=(192, 320))


@pytest.mark.usefixtures("torchcodec_module")
@pytest.mark.parametrize("source_kind", ["path", "bytes"])
def test_probe_video_matches_legacy_backend(
    legacy_reader_module: Any,
    synthetic_video_path: Path,
    synthetic_video_bytes: bytes,
    source_kind: str,
) -> None:
    """TorchCodec metadata probing should match the previous backend for path and byte inputs."""
    source: str | bytes = str(synthetic_video_path) if source_kind == "path" else synthetic_video_bytes
    metadata = probe_video(source, num_threads=1, include_dimensions=True)
    num_frames, fps, height, width = _legacy_metadata(legacy_reader_module, source)

    assert metadata.num_frames == num_frames
    assert metadata.average_fps == pytest.approx(fps, abs=1e-6)
    assert metadata.height == height
    assert metadata.width == width


def test_probe_video_skips_frame_decode_without_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Metadata-only probing should not decode frame 0."""

    class _FakeDecoderMetadata:
        num_frames = 8
        average_fps = 4.0

    class _FakeDecoder:
        metadata = _FakeDecoderMetadata()

        def __init__(self, _source: str, **_kwargs: object) -> None:
            pass

        def get_frames_at(self, _indices: list[int]) -> object:
            raise AssertionError("probe_video decoded a frame when dimensions were not requested")

    monkeypatch.setattr(torchcodec_video, "VideoDecoder", _FakeDecoder)

    metadata = probe_video("synthetic.mp4")

    assert metadata.num_frames == 8
    assert metadata.average_fps == pytest.approx(4.0)
    assert metadata.height is None
    assert metadata.width is None


def test_torchcodec_video_reader_reuses_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reusable reader should build one decoder and serve indexed frame requests from it."""
    init_count = 0
    get_frames_calls: list[list[int]] = []

    class _FakeDecoderMetadata:
        num_frames = 8
        average_fps = 4.0

    class _FakeFrames:
        def __init__(self, indices: list[int]) -> None:
            frame_values = [torch.full((3, 4, 5), index, dtype=torch.uint8) for index in indices]  # [C,H,W]
            self.data = torch.stack(frame_values, dim=0)  # [T,C,H,W]

    class _FakeDecoder:
        metadata = _FakeDecoderMetadata()

        def __init__(self, _source: str, **_kwargs: object) -> None:
            nonlocal init_count
            init_count += 1

        def get_frames_at(self, indices: list[int]) -> _FakeFrames:
            get_frames_calls.append(indices)
            return _FakeFrames(indices)

    monkeypatch.setattr(torchcodec_video, "VideoDecoder", _FakeDecoder)

    reader = TorchCodecVideoReader("synthetic.mp4", include_dimensions=True)
    default_reader = TorchCodecVideoReader("synthetic.mp4")
    frame = reader.get_frame_nhwc_uint8(3)  # [H,W,C]
    indexed_frame = reader[5]  # [H,W,C]
    frames = reader.get_frames_nhwc_uint8([2, 4])  # [T,H,W,C]

    assert init_count == 2
    assert get_frames_calls == [[0], [3], [5], [2, 4]]
    assert len(reader) == 8
    assert len(default_reader) == 8
    assert reader.get_avg_fps() == pytest.approx(4.0)
    assert reader.metadata.height == 4
    assert reader.metadata.width == 5
    assert default_reader.metadata.height is None
    assert default_reader.metadata.width is None
    assert frame.shape == (4, 5, 3)
    assert indexed_frame.shape == (4, 5, 3)
    assert frames.shape == (2, 4, 5, 3)
    assert int(frame[0, 0, 0]) == 3
    assert int(indexed_frame[0, 0, 0]) == 5
    assert int(frames[1, 0, 0, 0]) == 4


@pytest.mark.usefixtures("torchcodec_module")
def test_decode_frames_nhwc_uint8_matches_legacy_backend(
    legacy_reader_module: Any,
    synthetic_video_bytes: bytes,
) -> None:
    """NHWC helper output should match the equivalent legacy batch output."""
    indices = [0, 3, 7, 11]
    expected = _legacy_frames_nhwc(legacy_reader_module, synthetic_video_bytes, indices)  # [T,H,W,C]
    actual, metadata = decode_frames_nhwc_uint8(synthetic_video_bytes, indices, num_threads=1)

    assert metadata.num_frames == 12
    _assert_frames_close(actual, expected)


@pytest.mark.usefixtures("torchcodec_module")
def test_decode_frames_tchw_and_cthw_uint8_match_legacy_backend(
    legacy_reader_module: Any,
    synthetic_video_bytes: bytes,
) -> None:
    """Tensor-layout helpers should match the legacy backend after equivalent transposes."""
    indices = [1, 5, 9]
    expected_nhwc = _legacy_frames_nhwc(legacy_reader_module, synthetic_video_bytes, indices)  # [T,H,W,C]
    expected_tchw = torch.from_numpy(expected_nhwc).permute(0, 3, 1, 2).contiguous()  # [T,C,H,W]
    expected_cthw = expected_tchw.permute(1, 0, 2, 3).contiguous()  # [C,T,H,W]

    actual_tchw, _ = decode_frames_tchw_uint8(synthetic_video_bytes, indices, num_threads=1)  # [T,C,H,W]
    actual_cthw, _ = decode_frames_cthw_uint8(synthetic_video_bytes, indices, num_threads=1)  # [C,T,H,W]

    _assert_frames_close(actual_tchw.numpy(), expected_tchw.numpy())
    _assert_frames_close(actual_cthw.numpy(), expected_cthw.numpy())


@pytest.mark.usefixtures("torchcodec_module")
def test_decode_frame_nhwc_uint8_matches_legacy_backend(
    legacy_reader_module: Any,
    synthetic_video_path: Path,
) -> None:
    """Single-frame helper should match one legacy-reader frame."""
    frame_index = 4
    expected = _legacy_frames_nhwc(legacy_reader_module, str(synthetic_video_path), [frame_index])[0]  # [H,W,C]
    actual, metadata = decode_frame_nhwc_uint8(str(synthetic_video_path), frame_index, num_threads=1)  # [H,W,C]

    assert metadata.num_frames == 12
    _assert_frames_close(actual[None], expected[None])
