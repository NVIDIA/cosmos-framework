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

import ast
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Literal
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("keep", "expected_range"), [("first", (0, 2)), ("last", (4, 6))])
def test_load_conditioning_video_decodes_only_requested_frames(
    monkeypatch: pytest.MonkeyPatch,
    keep: Literal["first", "last"],
    expected_range: tuple[int, int],
) -> None:
    torch = pytest.importorskip("torch")

    from cosmos_framework.inference.preprocessing import images as vision

    # The decoder runs with this rank's share of the host threads (main fc6146a86d3); a count other than 1 tells it
    # apart from a constant (Area A decision, Slack 2026-10-22, on the inference line's Area A bundle item 6).
    host_threads = 3
    monkeypatch.setattr(vision, "host_threads_per_local_rank", lambda: host_threads)
    source_frames = torch.arange(6 * 4 * 8 * 3, dtype=torch.uint8).reshape(6, 4, 8, 3)  # [T,H,W,3]
    decoded_ranges: list[tuple[int, int]] = []

    class FakeVideoDecoder:
        metadata = SimpleNamespace(average_fps=24.0)

        def __init__(
            self,
            source: Path,
            *,
            device: str,
            dimension_order: str,
            num_ffmpeg_threads: int,
        ) -> None:
            assert source == Path("source.mp4")
            assert device == "cpu"
            assert dimension_order == "NHWC"
            assert num_ffmpeg_threads == host_threads
            self.frames: Any = source_frames

        def __len__(self) -> int:
            return len(self.frames)

        def get_frames_in_range(self, start: int, stop: int) -> SimpleNamespace:
            decoded_ranges.append((start, stop))
            pts_seconds = torch.arange(start, stop, dtype=torch.float64) / 24.0  # [T]
            return SimpleNamespace(data=self.frames[start:stop], pts_seconds=pts_seconds)  # [T,H,W,3]

    monkeypatch.setattr(vision, "VideoDecoder", FakeVideoDecoder)
    audio_decoder_mock = Mock()
    monkeypatch.setattr(vision, "AudioDecoder", audio_decoder_mock)

    frames = vision.load_conditioning_video(  # [3,T,H,W]
        Path("source.mp4"),
        target_h=4,
        target_w=8,
        max_frames=2,
        keep=keep,
    )
    audio_decoder_mock.assert_not_called()
    expected = source_frames[slice(*expected_range)].permute(0, 3, 1, 2).float()  # [T,3,H,W]
    expected = (expected / 127.5 - 1.0).permute(1, 0, 2, 3)  # [3,T,H,W]

    assert decoded_ranges == [expected_range]
    assert torch.equal(frames, expected)


def _patch_decoded_frames(monkeypatch: pytest.MonkeyPatch, vision: ModuleType, first_frame_index: int) -> Any:
    """Stub the video decode as 5 frames @ 24 fps starting at ``first_frame_index``."""
    torch = pytest.importorskip("torch")
    frames = torch.zeros(3, 5, 4, 8)  # [3,T,H,W]
    pts_seconds = torch.arange(first_frame_index, first_frame_index + 5, dtype=torch.float64) / 24.0  # [T]
    monkeypatch.setattr(vision, "_decode_conditioning_video", lambda *args, **kwargs: (frames, pts_seconds, 24.0))
    return frames


@pytest.mark.L0
@pytest.mark.CPU
def test_load_conditioning_media_without_audio_returns_empty_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.inference.preprocessing import images as vision

    frames = _patch_decoded_frames(monkeypatch, vision, first_frame_index=0)
    # Mirrors torchcodec 0.10.0/0.14.0 AudioDecoder.__init__: ValueError iff best_audio_stream_index is None.
    audio_decoder_mock = Mock(
        side_effect=ValueError(
            "The best audio stream is unknown and there is no specified stream. \n"
            "This should never happen. Please report an issue following the steps in <link>"
        )
    )
    monkeypatch.setattr(vision, "AudioDecoder", audio_decoder_mock)
    warning_mock = Mock()
    monkeypatch.setattr(vision.log, "warning", warning_mock)

    media = vision.load_conditioning_media(Path("source.mp4"), target_h=4, target_w=8, max_frames=5)

    audio_decoder_mock.assert_called_once_with(Path("source.mp4"))
    assert media.frames is frames
    assert media.audio.numel() == 0
    assert media.info == {"video_fps": 24.0, "audio_fps": None}
    warning_mock.assert_called_once()
    message = warning_mock.call_args.args[0]
    assert "No audio stream in source.mp4" in message
    assert "This should never happen" not in message
    assert warning_mock.call_args.kwargs == {"rank0_only": False}


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("failing_call", ["constructor", "range_decode"])
def test_load_conditioning_media_propagates_audio_decode_errors(
    monkeypatch: pytest.MonkeyPatch, failing_call: str
) -> None:
    from cosmos_framework.inference.preprocessing import images as vision

    _patch_decoded_frames(monkeypatch, vision, first_frame_index=0)
    error = RuntimeError("Failed to open input buffer")
    if failing_call == "constructor":
        audio_decoder_mock = Mock(side_effect=error)
    else:
        audio_decoder_mock = Mock(return_value=SimpleNamespace(get_samples_played_in_range=Mock(side_effect=error)))
    monkeypatch.setattr(vision, "AudioDecoder", audio_decoder_mock)

    with pytest.raises(RuntimeError, match="Failed to open input buffer"):
        vision.load_conditioning_media(Path("source.mp4"), target_h=4, target_w=8, max_frames=5)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("keep", "first_frame_index"), [("first", 0), ("last", 10)])
def test_load_conditioning_media_zero_fills_window_outside_audio_stream(
    monkeypatch: pytest.MonkeyPatch, keep: Literal["first", "last"], first_frame_index: int
) -> None:
    torch = pytest.importorskip("torch")

    from cosmos_framework.inference.preprocessing import images as vision

    _patch_decoded_frames(monkeypatch, vision, first_frame_index=first_frame_index)
    # torchcodec 0.10.0/0.14.0 raise this (not empty samples) when [start, stop) misses the stream;
    # TORCH_CHECK prefixes the message with the C++ function and file location.
    get_samples = Mock(
        side_effect=RuntimeError(
            "getFramesPlayedInRangeAudio, /torchcodec/src/torchcodec/_core/SingleStreamDecoder.cpp:1280, "
            "No audio frames were decoded. This is probably because start_seconds is too high(0.416667),"
            "or because stop_seconds(0.625000) is too low."
        )
    )
    monkeypatch.setattr(
        vision,
        "AudioDecoder",
        Mock(
            return_value=SimpleNamespace(
                get_samples_played_in_range=get_samples,
                metadata=SimpleNamespace(sample_rate=48, num_channels=2),
            )
        ),
    )

    media = vision.load_conditioning_media(Path("source.mp4"), target_h=4, target_w=8, max_frames=5, keep=keep)

    get_samples.assert_called_once()
    assert media.audio.shape == (2, 10)
    assert torch.count_nonzero(media.audio) == 0
    assert media.info == {"video_fps": 24.0, "audio_fps": 48}


@pytest.mark.L0
@pytest.mark.CPU
def test_load_conditioning_media_range_decodes_and_aligns_late_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")

    from cosmos_framework.inference.preprocessing import images as vision

    _patch_decoded_frames(monkeypatch, vision, first_frame_index=10)
    # 5 frames @ 24 fps -> 10 samples @ 48 Hz; the audio stream starts 4 samples late and ends 1 early.
    get_samples = Mock(
        side_effect=lambda start, stop: SimpleNamespace(
            data=torch.ones(2, 5), pts_seconds=start + 4 / 48, sample_rate=48
        )
    )
    monkeypatch.setattr(
        vision, "AudioDecoder", Mock(return_value=SimpleNamespace(get_samples_played_in_range=get_samples))
    )

    media = vision.load_conditioning_media(Path("source.mp4"), target_h=4, target_w=8, max_frames=5, keep="last")

    get_samples.assert_called_once()
    start, stop = get_samples.call_args.args
    assert start == pytest.approx(10 / 24)
    assert stop == pytest.approx(15 / 24)
    assert media.audio.shape == (2, 10)
    assert torch.count_nonzero(media.audio[:, :4]) == 0
    assert torch.all(media.audio[:, 4:9] == 1)
    assert torch.count_nonzero(media.audio[:, 9:]) == 0
    assert media.info == {"video_fps": 24.0, "audio_fps": 48}


@pytest.mark.L0
@pytest.mark.CPU
def test_probe_media_hw_matches_full_decode_shape(tmp_path: Path) -> None:
    """The geometry probe agrees with the full video decode and with PIL for images."""
    pytest.importorskip("torch")
    av = pytest.importorskip("av")

    from cosmos_framework.inference.preprocessing import images as vision

    path = tmp_path / "lossless.mkv"
    pixels = np.zeros((3, 8, 10, 3), dtype=np.uint8)  # [T,H,W,C]
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("ffv1", rate=12)
        stream.width = 10
        stream.height = 8
        stream.pix_fmt = "bgr0"
        for frame_pixels in pixels:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame_pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    full, _ = vision.read_media_frames(path, max_frames=3)  # [C,T,H,W]
    assert vision.probe_media_hw(path) == (full.shape[2], full.shape[3]) == (8, 10)

    image_path = tmp_path / "frame.png"
    Image.fromarray(np.zeros((6, 9, 3), dtype=np.uint8)).save(image_path)
    assert vision.probe_media_hw(image_path) == (6, 9)
    with pytest.raises(ValueError, match="Unsupported media extension"):
        vision.probe_media_hw(tmp_path / "clip.txt")


# ---- RF-032 follow-up 2: the video-loader nodes of the retired videos.py (86d7 copies) now exercise images.py's T bodies ----

_VL_FRAME_COUNT, _VL_HEIGHT, _VL_WIDTH, _VL_FPS = 7, 4, 6, 24.0
_LEGACY_VISION_SOURCE = "packages/cosmos3/cosmos3/vision.py"


def _vl_source_frames(height: int = _VL_HEIGHT, width: int = _VL_WIDTH) -> Any:
    """Distinct uint8 NHWC frames shaped like a TorchCodec ``dimension_order="NHWC"`` batch."""
    torch = pytest.importorskip("torch")
    values = torch.arange(_VL_FRAME_COUNT * height * width * 3, dtype=torch.int64) % 251
    return values.to(torch.uint8).reshape(_VL_FRAME_COUNT, height, width, 3)  # [N,H,W,3]


class _VlFakeVideoDecoder:
    """Stands in for ``torchcodec.decoders.VideoDecoder``: NHWC uint8 frames and range decoding only."""

    calls: list[tuple[Any, ...]] = []
    frame_size: tuple[int, int] = (_VL_HEIGHT, _VL_WIDTH)

    def __init__(self, source: Path, **kwargs: Any) -> None:
        torch = pytest.importorskip("torch")
        type(self).calls.append(("init", Path(source), kwargs))
        self.metadata = SimpleNamespace(average_fps=_VL_FPS)
        self._frames = _vl_source_frames(*type(self).frame_size)  # [N,H,W,3]
        self._torch = torch

    def __len__(self) -> int:
        return _VL_FRAME_COUNT

    def get_frames_in_range(self, start: int, stop: int) -> SimpleNamespace:
        type(self).calls.append(("range", start, stop))
        pts_seconds = self._torch.arange(start, stop, dtype=self._torch.float64) / _VL_FPS  # [T]
        return SimpleNamespace(data=self._frames[start:stop], pts_seconds=pts_seconds)


@pytest.fixture
def vl_fake_decoder(monkeypatch: pytest.MonkeyPatch) -> type[_VlFakeVideoDecoder]:
    pytest.importorskip("torchvision")
    from cosmos_framework.inference.preprocessing import images

    _VlFakeVideoDecoder.calls.clear()
    monkeypatch.setattr(_VlFakeVideoDecoder, "frame_size", (_VL_HEIGHT, _VL_WIDTH))
    monkeypatch.setattr(images, "VideoDecoder", _VlFakeVideoDecoder)
    # The T body sizes FFmpeg and the CPU resize by the rank's host-thread share; pin it for the call assertions.
    monkeypatch.setattr(images, "host_threads_per_local_rank", lambda: 1)
    return _VlFakeVideoDecoder


def _vl_expected_frames(source: Any, start: int, stop: int) -> Any:
    """The original normalization of NHWC uint8 frames ``start:stop`` into ``[3,T,H,W]`` in [-1, 1]."""
    return source[start:stop].permute(3, 0, 1, 2).float() / 127.5 - 1.0  # [3,T,H,W]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("keep", ["first", "last"])
def test_short_video_returns_every_decoded_frame(
    vl_fake_decoder: type[_VlFakeVideoDecoder], tmp_path: Path, keep: Literal["first", "last"]
) -> None:
    torch = pytest.importorskip("torch")
    from cosmos_framework.inference.preprocessing import images

    frames = images.load_conditioning_video(tmp_path / "short.mp4", _VL_HEIGHT, _VL_WIDTH, 9, keep=keep)  # [3,T,H,W]

    assert vl_fake_decoder.calls[0] == (
        "init",
        tmp_path / "short.mp4",
        {"device": "cpu", "dimension_order": "NHWC", "num_ffmpeg_threads": 1},
    )
    assert vl_fake_decoder.calls[1] == ("range", 0, _VL_FRAME_COUNT)
    assert frames.shape == (3, _VL_FRAME_COUNT, _VL_HEIGHT, _VL_WIDTH)
    assert torch.equal(frames, _vl_expected_frames(_vl_source_frames(), 0, _VL_FRAME_COUNT))


@pytest.mark.L0
@pytest.mark.CPU
def test_frames_are_resized_and_cropped_with_the_shared_image_helper(
    vl_fake_decoder: type[_VlFakeVideoDecoder], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    torch = pytest.importorskip("torch")
    from cosmos_framework.inference.preprocessing import images

    monkeypatch.setattr(vl_fake_decoder, "frame_size", (10, 9))  # taller and wider than the 4x6 target

    frames = images.load_conditioning_video(tmp_path / "large.mp4", _VL_HEIGHT, _VL_WIDTH, 3)  # [3,T,H,W]

    source_tchw = _vl_source_frames(10, 9)[:3].permute(0, 3, 1, 2).float()  # [T,3,10,9]
    expected = images._resize_and_center_crop(source_tchw, _VL_HEIGHT, _VL_WIDTH) / 127.5 - 1.0  # [T,3,4,6]
    assert frames.shape == (3, 3, _VL_HEIGHT, _VL_WIDTH)
    assert torch.equal(frames, expected.permute(1, 0, 2, 3))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("keep", "expected_range"), [("first", (0, 5)), ("last", (2, 7))])
def test_load_conditioning_video_decodes_only_requested_frames_with_pinned_host_threads(
    vl_fake_decoder: type[_VlFakeVideoDecoder],
    tmp_path: Path,
    keep: Literal["first", "last"],
    expected_range: tuple[int, int],
) -> None:
    # REVIEW-15217 M4: the T original of this node (above, unmarked, manifest row :9760) asserts `num_ffmpeg_threads == 1`
    # and fails under the T body, which sizes FFmpeg by `host_threads_per_local_rank()` (routed to Area A / MR-I). The
    # retired videos_test.py node that kept the requested-frames behaviour executable is ported here with that call
    # pinned to 1 by the fixture.
    torch = pytest.importorskip("torch")
    from cosmos_framework.inference.preprocessing import images

    video_path = tmp_path / "conditioning.mp4"

    frames = images.load_conditioning_video(video_path, _VL_HEIGHT, _VL_WIDTH, 5, keep=keep)  # [3,T,H,W]

    assert vl_fake_decoder.calls == [
        ("init", video_path, {"device": "cpu", "dimension_order": "NHWC", "num_ffmpeg_threads": 1}),
        ("range", *expected_range),
    ]
    assert isinstance(frames, torch.Tensor)
    assert frames.shape == (3, 5, _VL_HEIGHT, _VL_WIDTH)
    assert frames.dtype == torch.float32
    # Same source and target size, so resize/crop are identities and the values are the exact normalization.
    assert torch.equal(frames, _vl_expected_frames(_vl_source_frames(), *expected_range))
    assert frames.min() >= -1.0 and frames.max() <= 1.0


def _vl_function(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text())
    return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)


def _vl_dump(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


def _legacy_vision_path() -> Path:
    root = next(parent for parent in Path(__file__).parents if (parent / _LEGACY_VISION_SOURCE).is_file())
    return root / _LEGACY_VISION_SOURCE


# compares against the legacy source tree, which the release does not carry


@pytest.mark.L0
@pytest.mark.CPU
def test_load_conditioning_media_opens_a_fresh_audio_decoder_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """RF-032-7 step 0: TorchCodec 0.14's ``AudioDecoder`` returns different samples from a second decode call on the same
    instance (``users/pzeren/sound_probe/work/audio_decoder_state_report.json``). The original (``vision.py:148-197``) opens one
    decoder per call and decodes once; keep it that way."""
    torch = pytest.importorskip("torch")
    from cosmos_framework.inference.preprocessing import images as vision

    _patch_decoded_frames(monkeypatch, vision, first_frame_index=0)
    instances: list[Any] = []

    class CountingAudioDecoder:
        metadata = SimpleNamespace(sample_rate=48000, num_channels=2)

        def __init__(self, source: Path) -> None:
            self.range_calls: list[tuple[float, float]] = []
            instances.append(self)

        def get_samples_played_in_range(self, start: float, stop: float) -> SimpleNamespace:
            self.range_calls.append((start, stop))
            return SimpleNamespace(data=torch.zeros(2, 10000), pts_seconds=start, sample_rate=48000)

    monkeypatch.setattr(vision, "AudioDecoder", CountingAudioDecoder)
    for _ in range(2):
        media = vision.load_conditioning_media(Path("source.mp4"), target_h=4, target_w=8, max_frames=5)
        assert tuple(media.audio.shape) == (2, 10000)
    assert len(instances) == 2 and all(len(instance.range_calls) == 1 for instance in instances)
