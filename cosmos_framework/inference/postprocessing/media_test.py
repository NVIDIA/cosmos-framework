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

"""Real encoding and storage handoff for training sample artifacts."""

from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
from PIL import Image

from cosmos_framework.inference.postprocessing import media
from cosmos_framework.inference.postprocessing.media import (
    decoded_vision_range,
    normalize_decoded_vision,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("frames", "extension", "quality", "backend_key"), [(1, ".jpg", 91, None), (3, ".mp4", 7, "sample-output")]
)
def test_s3_upload_contains_the_same_encoded_media_as_local_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frames: int, extension: str, quality: int, backend_key: str | None
) -> None:
    sample = torch.linspace(0, 1, 3 * frames * 16 * 16).reshape(3, frames, 16, 16)  # [C,T,H,W]
    local_base = tmp_path / "reference"
    media.save_img_or_video(sample, str(local_base), fps=12, quality=quality)
    expected = local_base.with_suffix(extension).read_bytes()
    destination = "s3://rundir/EveryNDrawSample/Iter000000500/camera"
    uploaded: list[Path] = []

    def upload(src: str, dst: str, *, backend_key: str | None = None) -> str:
        path = Path(src)
        assert path.is_file() and path.read_bytes() == expected
        assert dst == destination + extension
        assert backend_key == ("sample-output" if frames > 1 else None)
        if frames == 1:
            with Image.open(path) as image:
                assert image.format == "JPEG" and image.size == (16, 16)
        else:
            with av.open(str(path)) as container:
                assert container.streams.video[0].average_rate == 12
                assert len(list(container.decode(video=0))) == frames
        uploaded.append(path)
        return dst

    monkeypatch.setattr(media.easy_io, "copyfile_from_local", upload)
    media.save_img_or_video(sample, destination, fps=12, quality=quality, backend_key=backend_key)
    assert len(uploaded) == 1
    assert not uploaded[0].parent.exists()


def test_upload_failure_propagates_and_cleans_up_local_artifact(monkeypatch: pytest.MonkeyPatch) -> None:
    attempted: list[Path] = []

    def fail_upload(src: str, dst: str, *, backend_key: str | None = None) -> str:
        attempted.append(Path(src))
        assert attempted[0].is_file()
        raise OSError("upload unavailable")

    monkeypatch.setattr(media.easy_io, "copyfile_from_local", fail_upload)
    sample = torch.zeros(3, 2, 16, 16, dtype=torch.uint8)  # [C,T,H,W]
    with pytest.raises(OSError, match="upload unavailable"):
        media.save_img_or_video(sample, "s3://rundir/sampling/camera")
    assert len(attempted) == 1
    assert not attempted[0].parent.exists()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64])
def test_a_float_clip_converted_a_frame_at_a_time_matches_the_whole_clip_conversion(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    monkeypatch.setattr(media, "_WRITER_CHUNK_ELEMENTS", 40)  # one 4x6x3 frame per slice
    torch.manual_seed(0)
    levels = torch.arange(256, dtype=torch.float64) / 255  # every level boundary
    values = torch.cat([levels, torch.rand(104, dtype=torch.float64) * 1.4 - 0.2])  # and values outside [0, 1]
    sample = values.reshape(3, 5, 4, 6).to(dtype)  # [C,T,H,W]

    pixels = media._to_writer_uint8(sample, "c t h w -> t h w c")  # [T,H,W,C]

    # The conversion save_img_or_video made on the whole clip before.
    expected = (sample.clamp(0, 1).float().numpy() * 255).transpose(1, 2, 3, 0).astype(np.uint8)  # [T,H,W,C]
    assert pixels.dtype == np.uint8 and pixels.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(pixels, expected)


def test_decoded_vision_range_is_the_active_decoders_declaration_and_the_wan_range_without_one() -> None:
    # legacy: inference.py:_decode_vision_latent reads get_output_range off the generation tokenizer, default "[-1,1]"
    assert decoded_vision_range(SimpleNamespace()) == "[-1,1]"
    assert decoded_vision_range(SimpleNamespace(tokenizer_vision_gen=None)) == "[-1,1]"
    assert decoded_vision_range(SimpleNamespace(tokenizer_vision_gen=SimpleNamespace())) == "[-1,1]"
    for declared in ("[-1,1]", "[0,1]"):
        codec = SimpleNamespace(get_output_range=lambda declared=declared: declared)
        assert decoded_vision_range(SimpleNamespace(tokenizer_vision_gen=codec)) == declared


def test_normalize_decoded_vision_keeps_a_display_range_decode_and_remaps_the_wan_range() -> None:
    vision = torch.tensor([-1.5, -1.0, -0.5, 0.0, 0.25, 1.0, 1.5]).reshape(1, 7, 1, 1)  # [C,F,H,W]
    # A [0,1] decoder (TAEHV Super) clamps on its own: its pixels pass through untouched, not even copied.
    assert normalize_decoded_vision(vision, "[0,1]") is vision
    remapped = normalize_decoded_vision(vision, "[-1,1]")
    torch.testing.assert_close(remapped.flatten(), torch.tensor([0.0, 0.0, 0.25, 0.5, 0.625, 1.0, 1.0]), rtol=0, atol=0)
    assert remapped.shape == vision.shape and remapped.dtype == vision.dtype
    with pytest.raises(ValueError) as unsupported:
        normalize_decoded_vision(vision, "[0,255]")
    assert str(unsupported.value) == "Unsupported vision decoder output range: [0,255]"
