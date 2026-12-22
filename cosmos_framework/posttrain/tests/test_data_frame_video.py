# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU content, chronology, and fail-closed frozen-video contracts."""

import copy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cosmos_framework.posttrain.data.packer import frame_video
from cosmos_framework.posttrain.data.packer.frame_video import materialize_frame_video, validate_frame_manifest
from cosmos_framework.posttrain.tests.helpers.frame_video import frame_manifest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_independent_reads_have_identical_pixels_timing_and_identity(tmp_path: Path) -> None:
    manifest = frame_manifest(tmp_path)
    frames, metadata, identity = materialize_frame_video(manifest)
    other, other_metadata, other_identity = materialize_frame_video(copy.deepcopy(manifest))
    assert metadata == other_metadata == {"fps": 2.0, "total_num_frames": 20, "frames_indices": [10, 12]}
    assert identity == other_identity
    for left, right in zip(frames, other, strict=True):
        np.testing.assert_array_equal(left, right)
    assert frames[0][0, 0].tolist() == [255, 0, 0]


def test_changed_frame_bytes_fail_before_processing(tmp_path: Path) -> None:
    manifest = frame_manifest(tmp_path)
    Image.new("RGB", (8, 8), "green").save(manifest["frames"][0]["path"])
    with pytest.raises(ValueError, match="digest"):
        materialize_frame_video(manifest)


@pytest.mark.parametrize("mutation", ["order", "future", "vfr", "duplicate", "version"])
def test_invalid_temporal_manifest_is_rejected(tmp_path: Path, mutation: str) -> None:
    manifest = frame_manifest(tmp_path)
    if mutation == "order":
        manifest["frames"].reverse()
    elif mutation == "future":
        manifest["cutoff"] = 5.0
    elif mutation == "vfr":
        manifest["frames"][1]["time"] = 5.8
    elif mutation == "duplicate":
        manifest["frames"][1] = dict(manifest["frames"][0])
    else:
        manifest["format"] = "unknown"
    with pytest.raises(ValueError):
        validate_frame_manifest(manifest)


def test_selection_revision_changes_content_identity(tmp_path: Path) -> None:
    manifest = frame_manifest(tmp_path)
    first = materialize_frame_video(manifest)[2]
    manifest["selection_revision"] = "different-selection-contract"
    assert materialize_frame_video(manifest)[2] != first


@pytest.mark.parametrize("kind", ["encoded", "decoded"])
def test_aggregate_resource_limits_apply_before_large_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    manifest = frame_manifest(tmp_path)
    if kind == "encoded":
        monkeypatch.setattr(frame_video, "MAX_ENCODED_BYTES", Path(manifest["frames"][0]["path"]).stat().st_size)
    else:
        monkeypatch.setattr(frame_video, "MAX_DECODED_PIXELS", 8 * 8)
    with pytest.raises(ValueError, match="aggregate"):
        materialize_frame_video(manifest)
