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

import pytest
import torch
import torchvision.transforms.functional as torchvision_F

from cosmos_framework.data.generator.processors.video_preprocess import (
    resize_and_center_crop_affine,
    resize_and_center_crop_tensor,
    resize_and_crop_affine,
    resize_and_crop_tensor,
    tensor_to_pil_images,
)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("source_hw", "target_hw"), [((60, 100), (30, 40)), ((48, 64), (96, 80)), ((64, 64), (32, 48))]
)
def test_resize_and_center_crop_affine_tracks_resampled_pixel_centers(
    source_hw: tuple[int, int], target_hw: tuple[int, int]
) -> None:
    height, width = source_hw
    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=torch.float64), torch.arange(width, dtype=torch.float64), indexing="ij"
    )  # [H,W], [H,W]
    # Resampling reproduces a linear ramp away from the border, so each output pixel
    # holds the source coordinate it samples.
    ramps = torch.stack((xs, ys))[None].float()  # [1,2,H,W]
    sampled = resize_and_center_crop_tensor(ramps, *target_hw)[0].double()  # [2,H',W']
    out_ys, out_xs = torch.meshgrid(
        torch.arange(target_hw[0], dtype=torch.float64), torch.arange(target_hw[1], dtype=torch.float64), indexing="ij"
    )  # [H',W'], [H',W']
    output = torch.stack((out_xs, out_ys, torch.ones_like(out_xs)), dim=-1)  # [H',W',3]
    source = output @ torch.linalg.inv(resize_and_center_crop_affine(source_hw, target_hw)).T  # [H',W',3]
    interior = (slice(4, -4), slice(4, -4))
    # Antialias taps at non-integer scales are slightly asymmetric, worth ~0.02 source pixels.
    torch.testing.assert_close(sampled[0][interior], source[..., 0][interior], atol=0.05, rtol=0)
    torch.testing.assert_close(sampled[1][interior], source[..., 1][interior], atol=0.05, rtol=0)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("source_hw", "target_hw", "zoom", "crop_center"),
    [
        ((60, 100), (30, 40), 1.3, (0.0, 1.0)),
        ((48, 64), (96, 80), 1.1, (0.8, 0.2)),
        ((64, 64), (32, 48), 1.0, (0.3, 0.5)),
    ],
)
def test_resize_and_crop_affine_tracks_resampled_pixel_centers(
    source_hw: tuple[int, int], target_hw: tuple[int, int], zoom: float, crop_center: tuple[float, float]
) -> None:
    height, width = source_hw
    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=torch.float64), torch.arange(width, dtype=torch.float64), indexing="ij"
    )  # [H,W], [H,W]
    ramps = torch.stack((xs, ys))[None].float()  # [1,2,H,W]
    sampled = resize_and_crop_tensor(ramps, *target_hw, zoom=zoom, crop_center=crop_center)[0].double()  # [2,H',W']
    out_ys, out_xs = torch.meshgrid(
        torch.arange(target_hw[0], dtype=torch.float64), torch.arange(target_hw[1], dtype=torch.float64), indexing="ij"
    )  # [H',W'], [H',W']
    output = torch.stack((out_xs, out_ys, torch.ones_like(out_xs)), dim=-1)  # [H',W',3]
    affine = resize_and_crop_affine(source_hw, target_hw, zoom=zoom, crop_center=crop_center)  # [3,3]
    source = output @ torch.linalg.inv(affine).T  # [H',W',3]
    interior = (slice(4, -4), slice(4, -4))
    torch.testing.assert_close(sampled[0][interior], source[..., 0][interior], atol=0.05, rtol=0)
    torch.testing.assert_close(sampled[1][interior], source[..., 1][interior], atol=0.05, rtol=0)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("source_hw", "target_hw"), [((60, 100), (30, 40)), ((47, 63), (30, 40))])
def test_resize_and_crop_at_zoom_one_and_center_is_the_center_crop(
    source_hw: tuple[int, int], target_hw: tuple[int, int]
) -> None:
    frames = torch.rand(2, 3, *source_hw)  # [T,C,H,W]
    torch.testing.assert_close(
        resize_and_crop_tensor(frames, *target_hw), resize_and_center_crop_tensor(frames, *target_hw), rtol=0, atol=0
    )
    torch.testing.assert_close(
        resize_and_crop_affine(source_hw, target_hw),
        resize_and_center_crop_affine(source_hw, target_hw),
        rtol=0,
        atol=0,
    )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("zoom", "crop_center"), [(0.9, (0.5, 0.5)), (1.2, (1.1, 0.5)), (float("nan"), (0.5, 0.5))])
def test_resize_and_crop_rejects_invalid_crops(zoom: float, crop_center: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="Crop"):
        resize_and_crop_affine((60, 100), (30, 40), zoom=zoom, crop_center=crop_center)


@pytest.mark.L0
@pytest.mark.CPU
def test_resize_and_center_crop_tensor_uses_cover_resize_without_aspect_squash() -> None:
    frames = torch.arange(1 * 3 * 4 * 4, dtype=torch.float32).reshape(1, 3, 4, 4)  # [T,C,H,W]

    result = resize_and_center_crop_tensor(frames, target_h=2, target_w=6)  # [T,C,target_h,target_w]

    cover_resized = torchvision_F.resize(frames, [6, 6], antialias=True)  # [T,C,6,6]
    expected = torchvision_F.center_crop(cover_resized, [2, 6])  # [T,C,2,6]
    direct_squashed = torchvision_F.resize(frames, [2, 6], antialias=True)  # [T,C,2,6]
    torch.testing.assert_close(result, expected)
    assert not torch.allclose(result, direct_squashed)


@pytest.mark.parametrize("num_frames", [1, 2, 3, 4])
@pytest.mark.L1
def test_tensor_to_pil_images_channels_first(num_frames: int) -> None:
    video = torch.zeros((3, num_frames, 4, 4), dtype=torch.uint8)  # [3,T,H,W]
    for index in range(num_frames):
        video[:, index] = index + 1

    frames = tensor_to_pil_images(video, channels_first=True)

    assert len(frames) == num_frames
    assert [frame.getpixel((0, 0)) for frame in frames] == [(index + 1,) * 3 for index in range(num_frames)]


@pytest.mark.L1
def test_tensor_to_pil_images_preserves_default_layout_inference() -> None:
    channel_first = torch.zeros((3, 2, 4, 4), dtype=torch.uint8)  # [3,T,H,W]
    time_first = channel_first.permute(1, 0, 2, 3)  # [T,3,H,W]
    longer_channel_first = torch.zeros((3, 4, 4, 4), dtype=torch.uint8)  # [3,T,H,W]

    assert len(tensor_to_pil_images(time_first)) == 2
    assert len(tensor_to_pil_images(longer_channel_first)) == 4
