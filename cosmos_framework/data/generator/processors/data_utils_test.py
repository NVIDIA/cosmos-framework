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

from cosmos_framework.data.generator.processors.data_utils import (
    get_vision_data_resolution,
    read_positive_int_metadata,
    slice_data_batch,
)

# ---------------------------------------------------------------------------
# read_positive_int_metadata
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_read_positive_int_metadata_reads_collated_tensor() -> None:
    metadata = torch.tensor([2, 4])  # [B]
    values = read_positive_int_metadata({"sample_n_views": metadata}, "sample_n_views", 2)

    assert values == [2, 4]


@pytest.mark.L0
def test_read_positive_int_metadata_unwraps_singleton_lists() -> None:
    metadata = torch.tensor([5])  # [1]
    values = read_positive_int_metadata(
        {"num_video_frames_per_view": [[metadata]]},
        "num_video_frames_per_view",
        1,
    )

    assert values == [5]


@pytest.mark.L0
def test_read_positive_int_metadata_rejects_non_scalar_entry() -> None:
    metadata = torch.tensor([2, 4])  # [2]
    with pytest.raises(ValueError, match="entries must be scalar"):
        read_positive_int_metadata({"sample_n_views": [metadata]}, "sample_n_views", 1)


# ---------------------------------------------------------------------------
# get_vision_data_resolution
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_resolution_256_square():
    assert get_vision_data_resolution((256, 256)) == "256"


@pytest.mark.L0
def test_resolution_256_rectangular():
    assert get_vision_data_resolution((128, 512)) == "256"


@pytest.mark.L0
def test_resolution_256_boundary():
    assert get_vision_data_resolution((256, 1024)) == "256"


@pytest.mark.L0
def test_resolution_480():
    assert get_vision_data_resolution((480, 640)) == "480"


@pytest.mark.L0
def test_resolution_480_upper_boundary():
    assert get_vision_data_resolution((640, 1024)) == "480"


@pytest.mark.L0
def test_resolution_720():
    assert get_vision_data_resolution((720, 1280)) == "720"


@pytest.mark.L0
def test_resolution_720_upper_boundary():
    assert get_vision_data_resolution((960, 960)) == "720"


@pytest.mark.L0
@pytest.mark.parametrize(
    "spatial_shape",
    [
        (1024, 1024),
        (1184, 880),
        (880, 1184),
        (1360, 768),
        (768, 1360),
    ],
)
def test_resolution_768_registered_shapes(spatial_shape: tuple[int, int]) -> None:
    assert get_vision_data_resolution(spatial_shape) == "768"


@pytest.mark.L0
@pytest.mark.parametrize(
    ("spatial_shape", "expected"),
    [
        ((1440, 1440), "1080"),
        ((1248, 1664), "1080"),
        ((1088, 1920), "1080"),
        ((1712, 1712), "1280"),
        ((1280, 2272), "1280"),
        ((1920, 1920), "1440"),
        ((1664, 2208), "1440"),
        ((1440, 2560), "1440"),
        ((2728, 2728), "2048"),
        ((2368, 3160), "2048"),
        ((2048, 3640), "2048"),
    ],
)
def test_resolution_high_tier_registered_shapes(spatial_shape: tuple[int, int], expected: str) -> None:
    assert get_vision_data_resolution(spatial_shape) == expected


@pytest.mark.L0
@pytest.mark.parametrize(
    "spatial_shape",
    [
        (992, 1024),
        (1080, 1920),
    ],
)
def test_resolution_freeform_above_720_routed_to_768(spatial_shape: tuple[int, int]) -> None:
    assert get_vision_data_resolution(spatial_shape) == "768"


@pytest.mark.L0
def test_resolution_unsupported_raises():
    with pytest.raises(ValueError, match="Unsupported resolution"):
        get_vision_data_resolution((2160, 3840))


@pytest.mark.L0
def test_resolution_min_dim_used():
    assert get_vision_data_resolution((1920, 480)) == "480"


# ---------------------------------------------------------------------------
# slice_data_batch — basic slicing
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_slice_tensor_from_start():
    batch = {"x": torch.arange(10)}
    result = slice_data_batch(batch, start=0, limit=3)
    assert torch.equal(result["x"], torch.tensor([0, 1, 2]))


@pytest.mark.L0
def test_slice_tensor_with_offset():
    batch = {"x": torch.arange(10)}
    result = slice_data_batch(batch, start=2, limit=5)
    assert torch.equal(result["x"], torch.tensor([2, 3, 4]))


@pytest.mark.L0
def test_slice_list_from_start():
    batch = {"labels": ["a", "b", "c", "d", "e"]}
    result = slice_data_batch(batch, start=0, limit=3)
    assert result["labels"] == ["a", "b", "c"]


@pytest.mark.L0
def test_slice_list_with_offset():
    batch = {"labels": ["a", "b", "c", "d", "e"]}
    result = slice_data_batch(batch, start=1, limit=4)
    assert result["labels"] == ["b", "c", "d"]


@pytest.mark.L0
def test_slice_preserves_non_sliceable_values():
    batch = {"x": torch.arange(5), "mode": "train", "scale": 2.5}
    result = slice_data_batch(batch, start=0, limit=3)
    assert torch.equal(result["x"], torch.tensor([0, 1, 2]))
    assert result["mode"] == "train"
    assert result["scale"] == 2.5


@pytest.mark.L0
def test_slice_mixed_types():
    batch = {
        "tensor": torch.ones(4, 3),
        "names": ["a", "b", "c", "d"],
        "flag": True,
    }
    result = slice_data_batch(batch, start=1, limit=3)
    assert result["tensor"].shape == (2, 3)
    assert result["names"] == ["b", "c"]
    assert result["flag"] is True


@pytest.mark.L0
def test_slice_does_not_mutate_original():
    original_tensor = torch.arange(5)
    original_list = [10, 20, 30, 40, 50]
    batch = {"t": original_tensor, "l": original_list}
    slice_data_batch(batch, start=0, limit=2)
    assert len(original_tensor) == 5
    assert len(original_list) == 5


@pytest.mark.L0
def test_slice_multi_item_images_alias_from_start():
    batch = {
        "num_vision_items_per_sample": [2, 2, 2],
        "images": ["src0", "tgt0", "src1", "tgt1", "src2", "tgt2"],
        "image_size": ["src0_size", "tgt0_size", "src1_size", "tgt1_size", "src2_size", "tgt2_size"],
        "caption": ["sample0", "sample1", "sample2"],
    }
    result = slice_data_batch(batch, start=0, limit=2)
    assert result["num_vision_items_per_sample"] == [2, 2]
    assert result["images"] == ["src0", "tgt0", "src1", "tgt1"]
    assert result["image_size"] == ["src0_size", "tgt0_size", "src1_size", "tgt1_size"]
    assert result["caption"] == ["sample0", "sample1"]


@pytest.mark.L0
def test_slice_multi_item_images_alias_with_offset():
    batch = {
        "num_vision_items_per_sample": [2, 3, 2],
        "images": ["s0_i0", "s0_i1", "s1_i0", "s1_i1", "s1_i2", "s2_i0", "s2_i1"],
        "videos": ["v0_i0", "v0_i1", "v1_i0", "v1_i1", "v1_i2", "v2_i0", "v2_i1"],
        "caption": ["sample0", "sample1", "sample2"],
    }
    result = slice_data_batch(batch, start=1, limit=3)
    assert result["num_vision_items_per_sample"] == [3, 2]
    assert result["images"] == ["s1_i0", "s1_i1", "s1_i2", "s2_i0", "s2_i1"]
    assert result["videos"] == ["v1_i0", "v1_i1", "v1_i2", "v2_i0", "v2_i1"]
    assert result["caption"] == ["sample1", "sample2"]


@pytest.mark.L0
@pytest.mark.parametrize(
    ("start", "limit", "expected_videos", "expected_routes"),
    [
        (0, 1, ["lr0", "hr0"], ["544", "1080"]),
        (0, 2, ["lr0", "hr0", "lr1", "hr1"], ["544", "1080", "544", "1080"]),
        (1, 2, ["lr1", "hr1"], ["544", "1080"]),
    ],
)
def test_slice_keeps_one_tokenizer_route_per_vision_item(
    start: int, limit: int, expected_videos: list[str], expected_routes: list[str]
) -> None:
    """Paired SR samples carry one tokenizer route per vision item, [LR, HR]."""
    batch = {
        "num_vision_items_per_sample": [2, 2],
        "video": ["lr0", "hr0", "lr1", "hr1"],
        "image_size": ["lr0_size", "hr0_size", "lr1_size", "hr1_size"],
        "vision_tokenizer_resolution": ["544", "1080", "544", "1080"],
        "caption": ["sample0", "sample1"],
    }
    result = slice_data_batch(batch, start=start, limit=limit)
    assert result["video"] == expected_videos
    assert result["vision_tokenizer_resolution"] == expected_routes
    assert len(result["image_size"]) == len(result["video"])


@pytest.mark.L0
def test_slice_follows_each_streams_own_item_counts():
    """A joint sample's range clips are counted separately from its camera clips."""
    batch = {
        "num_vision_items_per_sample": [2, 2],
        "num_lidar_items_per_sample": [3, 3],
        "num_radar_items_per_sample": [2, 2],
        "video": ["cam0_ctrl", "cam0_tgt", "cam1_ctrl", "cam1_tgt"],
        "lidar": ["s0_r0", "s0_r1", "s0_r2", "s1_r0", "s1_r1", "s1_r2"],
        "radar": ["s0_map", "s0_radar", "s1_map", "s1_radar"],
    }
    result = slice_data_batch(batch, start=0, limit=1)
    assert result["video"] == ["cam0_ctrl", "cam0_tgt"]
    assert result["lidar"] == ["s0_r0", "s0_r1", "s0_r2"]
    assert result["radar"] == ["s0_map", "s0_radar"]
    assert result["num_lidar_items_per_sample"] == [3]
    assert result["num_radar_items_per_sample"] == [2]


# ---------------------------------------------------------------------------
# slice_data_batch — end-index semantics
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_slice_limit_is_end_index():
    """limit is an end-index, not a count."""
    batch = {"x": torch.arange(10)}
    result = slice_data_batch(batch, start=3, limit=6)
    assert torch.equal(result["x"], torch.tensor([3, 4, 5]))
    assert result["x"].shape[0] == 3


# ---------------------------------------------------------------------------
# slice_data_batch — validation
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_slice_negative_start_raises():
    with pytest.raises(AssertionError, match="positive"):
        slice_data_batch({"x": torch.arange(5)}, start=-1, limit=3)


@pytest.mark.L0
def test_slice_zero_limit_raises():
    with pytest.raises(AssertionError, match="positive"):
        slice_data_batch({"x": torch.arange(5)}, start=0, limit=0)


@pytest.mark.L0
def test_slice_start_not_less_than_limit_raises():
    with pytest.raises(AssertionError, match="Start must be less than limit"):
        slice_data_batch({"x": torch.arange(5)}, start=3, limit=3)
