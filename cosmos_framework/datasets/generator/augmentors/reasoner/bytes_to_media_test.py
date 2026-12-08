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

"""media_policy="per_item": BytesToMedia decodes every video by the processor's saved config and leaves images alone."""

import io
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from PIL import Image
from torchcodec import FrameBatch

from cosmos_framework.data.reasoner.processors.qwen3vl_processor import VIDEO_BUDGET_RESIZED_KEY
from cosmos_framework.data.reasoner.processors.video_source_metadata import VIDEO_METADATA_KEY
from cosmos_framework.datasets.generator.augmentors.reasoner import bytes_to_media
from cosmos_framework.datasets.generator.augmentors.reasoner.bytes_to_media import BytesToMedia
from cosmos_framework.datasets.generator.reasoner import video_decoder_qwen as decoder
from cosmos_framework.datasets.generator.reasoner.video_decoder_qwen import VideoDecodeTimeoutError

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _hf_config(
    image_size: dict[str, int], video_size: dict[str, int], fps: float, min_frames: int = 4, max_frames: int = 768
) -> SimpleNamespace:
    """What the Qwen3-VL wrapper's HF processor exposes from the saved preprocessor configs."""
    return SimpleNamespace(
        image_processor=SimpleNamespace(size=image_size),
        video_processor=SimpleNamespace(size=video_size, fps=fps, min_frames=min_frames, max_frames=max_frames),
    )


def _wrapper(hf_config: SimpleNamespace | None) -> SimpleNamespace:
    """Qwen3-VL geometry: 16-pixel patches merged 2x2, two-frame temporal patches."""
    return SimpleNamespace(
        use_smart_resize=True,
        patch_size=16,
        merge_size=2,
        temporal_patch_size=2,
        min_height_width=256,
        processor=hf_config,
    )


# The released Qwen3-VL processor configs: 64 to 16,384 tokens per image, 2 fps and 12,288 tokens per video.
_STOCK = _hf_config(
    {"shortest_edge": 65_536, "longest_edge": 16_777_216}, {"shortest_edge": 4_096, "longest_edge": 25_165_824}, 2
)
# A processor config tuned to Kimi K3's media budgets: no image upscale below 1 token, 12.8 MP per image, 8 fps and
# K3's 655,360 x 14^2 pixels per video (62,720 Qwen3-VL tokens), as the probe in tracked change's thread saved and reloaded.
_TUNED = _hf_config(
    {"shortest_edge": 1024, "longest_edge": 12_845_056}, {"shortest_edge": 131_072, "longest_edge": 128_450_560}, 8
)


def _install_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 10 s, 30 fps, 360x640 video; every pixel of frame i equals i % 256."""

    class Reader:
        metadata = SimpleNamespace(num_frames=300, average_fps=30.0)

        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def get_frames_at(self, indices: list[int]) -> FrameBatch:
            data = torch.stack([torch.full((3, 360, 640), index % 256, dtype=torch.uint8) for index in indices])
            seconds = torch.tensor(indices, dtype=torch.float64) / 30.0  # [t]
            return FrameBatch(data=data, pts_seconds=seconds, duration_seconds=torch.full_like(seconds, 1 / 30.0))

    monkeypatch.setattr(decoder, "VideoDecoder", Reader)


def _per_item(hf_config: SimpleNamespace = _STOCK, **kwargs: Any) -> BytesToMedia:
    return BytesToMedia(processor=_wrapper(hf_config), is_input_pickle_byptes=False, media_policy="per_item", **kwargs)


def _png(size: tuple[int, int]) -> bytes:
    encoded = io.BytesIO()
    Image.new("RGB", size).save(encoded, format="PNG")
    return encoded.getvalue()


def test_videos_are_decoded_by_the_processor_config_and_images_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_reader(monkeypatch)

    output = _per_item()({"media": {"video_0.mp4": b"encoded video", "image_0.png": _png((3000, 2048))}})

    video = output["media"]["video_0.mp4"]
    indices = video[VIDEO_METADATA_KEY]["frames_indices"]
    assert len(indices) == 20 and (indices[0], indices[-1]) == (0, 299)  # 10 s at the stock config's 2 fps
    assert [frame.getpixel((0, 0))[0] for frame in video["videos"]] == [index % 256 for index in indices]
    assert video["videos"][0].size == (640, 352)  # native 360p fits the 12,288-token budget; on the 32-pixel grid
    assert video[VIDEO_METADATA_KEY]["fps"] == 30.0 and video[VIDEO_BUDGET_RESIZED_KEY] is True
    assert output["media"]["image_0.png"].size == (3000, 2048)  # decoded, not resized: the processor sizes images


@pytest.mark.parametrize("media_policy", ["per_item", "budget"])
def test_an_image_key_naming_video_is_decoded_as_an_image(monkeypatch: pytest.MonkeyPatch, media_policy: str) -> None:
    # Tracking frames such as "molmo2_videotrack_..._image_0.jpg" name "video" but are images the conversation
    # refers to as {"type": "image"}; decoding them as one-frame videos broke tokenization under per_item.
    _install_reader(monkeypatch)
    augmentor = BytesToMedia(processor=_wrapper(_STOCK), is_input_pickle_byptes=False, media_policy=media_policy)
    names = ("molmo2_videotrack_v1_uavdt_track17_32_image_0.jpg", "video_frame_1.JPEG", "videotrack_crop.png")

    output = augmentor({"media": {name: _png((40, 30)) for name in names} | {"video_0.mp4": b"encoded video"}})

    for name in names:
        assert isinstance(output["media"][name], Image.Image) and output["media"][name].size == (40, 30)
    assert isinstance(output["media"]["video_0.mp4"], dict)  # a real video key still decodes as video


@pytest.mark.parametrize(
    ("name", "is_video", "is_image"),
    [
        ("clip.mp4", True, False),
        ("image_sequence.mp4", True, False),  # the extension wins over "image" in the name
        ("videotrack_image_0.jpg", False, True),  # and over "video" in the name
        ("frame.PNG", False, True),
        ("video_0", True, False),  # no known extension: the name decides
        ("image_0", False, True),
        ("control_input_depth", True, False),
        ("caption.txt", False, False),
    ],
)
def test_the_extension_decides_before_the_name(name: str, is_video: bool, is_image: bool) -> None:
    augmentor = BytesToMedia(processor=_wrapper(_STOCK), is_input_pickle_byptes=False, media_policy="per_item")
    assert augmentor._is_video_key(name) is is_video
    assert (not is_video and BytesToMedia._is_image_key(name)) is is_image


def test_a_tuned_processor_config_changes_the_video_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_reader(monkeypatch)

    output = _per_item(_TUNED)({"media": {"video_0.mp4": b"encoded video"}})

    video = output["media"]["video_0.mp4"]
    assert len(video["videos"]) == 80 and video["videos"][0].size == (640, 352)  # 10 s at the config's 8 fps, native
    policy = _per_item(_TUNED).per_item_policy
    assert (policy.video_fps, policy.video_total_tokens) == (8.0, 62_720)
    assert (policy.video_min_frames, policy.video_max_frames, policy.video_min_pair_tokens) == (4, 768, 32)


def test_explicit_video_rules_replace_the_processor_config(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_reader(monkeypatch)

    augmentor = _per_item(_TUNED, video_fps=4.0)
    output = augmentor({"media": {"video_0.mp4": b"encoded video"}})

    assert len(output["media"]["video_0.mp4"]["videos"]) == 40
    assert (augmentor.per_item_policy.video_fps, augmentor.per_item_policy.video_total_tokens) == (4.0, 62_720)


def test_budget_mode_builds_no_per_item_rule() -> None:
    assert BytesToMedia(processor=_wrapper(_STOCK), is_input_pickle_byptes=False).per_item_policy is None


def test_per_item_needs_a_smart_resizing_processor_with_a_saved_config() -> None:
    with pytest.raises(ValueError, match="smart-resizes"):
        BytesToMedia(processor=SimpleNamespace(use_smart_resize=False), media_policy="per_item")
    with pytest.raises(ValueError, match="saved config"):
        BytesToMedia(processor=_wrapper(None), media_policy="per_item")
    with pytest.raises(ValueError, match="saved config"):  # the video rule has no other source
        BytesToMedia(processor=_wrapper(None), media_policy="per_item", video_fps=2.0, video_total_tokens=12_288)


@pytest.mark.parametrize(
    "option",
    [
        {"use_start_frame_end_frame": True},
        {"random_augmentation": True},
        {"video_temporal_mode": "framewise"},
    ],
)
def test_per_item_rejects_options_it_cannot_honor(option: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="per_item"):
        BytesToMedia(processor=_wrapper(_STOCK), media_policy="per_item", **option)


def test_decode_timeouts_propagate_or_skip_the_video(monkeypatch: pytest.MonkeyPatch) -> None:
    def times_out(*args: object, **kwargs: object) -> None:
        raise VideoDecodeTimeoutError("slow worker")

    monkeypatch.setattr(bytes_to_media, "decode_presented_video", times_out)
    with pytest.raises(VideoDecodeTimeoutError):
        _per_item(raise_on_decode_timeout=True)({"media": {"video_0.mp4": b"encoded video"}})

    def gives_up(*args: object, **kwargs: object) -> None:
        return None

    monkeypatch.setattr(bytes_to_media, "decode_presented_video", gives_up)
    assert "video_0.mp4" not in _per_item()({"media": {"video_0.mp4": b"encoded video"}})["media"]


def test_a_corrupt_video_is_skipped_with_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("corrupt stream")

    monkeypatch.setattr(bytes_to_media, "decode_presented_video", broken)
    output = _per_item()({"media": {"video_0.mp4": b"encoded video", "image_0.png": _png((32, 16))}})

    assert set(output["media"]) == {"image_0.png"}  # the tokenizer drops the row when a turn names the missing video


@pytest.mark.parametrize("extract_audio", [False, True])
@pytest.mark.parametrize("has_soundtrack", [False, True])
def test_per_item_preserves_audio_decode_and_visual_policy(
    monkeypatch: pytest.MonkeyPatch, extract_audio: bool, has_soundtrack: bool
) -> None:
    _install_reader(monkeypatch)
    waveform = torch.zeros(320)  # [N_audio]
    decoded: list[bytes] = []

    def decode_audio(self: BytesToMedia, data: bytes, identifier: str) -> torch.Tensor | None:  # returns [N_audio]
        decoded.append(data)
        return waveform if has_soundtrack or data == b"standalone audio" else None

    monkeypatch.setattr(BytesToMedia, "_bytes_to_audio_waveform", decode_audio)
    output = _per_item(_TUNED, extract_audio=extract_audio)(
        {"media": {"video.mp4": b"video", "image.png": _png((32, 32)), "audio.wav": b"standalone audio"}}
    )["media"]

    assert len(output["video.mp4"]["videos"]) == 80  # 10 s at the preset's 8 fps, with or without audio.
    assert output["image.png"].size == (32, 32)
    assert output["audio.wav"] is waveform
    assert decoded == ([b"video", b"standalone audio"] if extract_audio else [b"standalone audio"])
    if extract_audio and has_soundtrack:
        assert output["video.mp4"]["audio"] is waveform
    else:
        assert "audio" not in output["video.mp4"]
