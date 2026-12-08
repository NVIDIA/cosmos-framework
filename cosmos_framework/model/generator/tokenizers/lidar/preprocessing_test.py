# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Validate Framework LiDAR readers on versioned and legacy sparse archives."""

import io
import json
import tarfile

import numpy as np
import pytest

from cosmos_framework.model.generator.tokenizers.lidar.preprocessing import (
    load_lidar_frames,
    load_prepared_lidar_video_3ch,
    load_prepared_range_video,
)
from cosmos_framework.model.generator.tokenizers.lidar.range_projection import (
    V0_TRANSFER_RANGE_PROJECTION,
    V1_TRANSFER_RANGE_PROJECTION,
    V1P2_TRANSFER_RANGE_PROJECTION,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def add_member(archive, name, data):
    member = tarfile.TarInfo(name)
    member.size = len(data)
    archive.addfile(member, io.BytesIO(data))


def write_scene(path, frame_ids, ranges, intensities=None):
    """Build a sparse archive from the reader's wire format, independent of the WSM renderer."""
    metadata = {"format_version": 2, "n_rows": ranges.shape[1], "n_columns": ranges.shape[2]}
    with tarfile.open(path, "w") as archive:
        add_member(archive, "scene.lidar_metadata.json", json.dumps(metadata).encode())
        for i, frame_id in enumerate(frame_ids):
            rows, cols = np.nonzero(ranges[i])
            fields = {
                "row": rows.astype(np.uint8),
                "col": cols.astype(np.uint16),
                "range": ranges[i][rows, cols].astype(np.float16),
            }
            if intensities is not None:
                fields["intensity"] = intensities[i][rows, cols].astype(np.float16)
            for field, values in fields.items():
                buffer = io.BytesIO()
                np.savez(buffer, values)
                add_member(archive, f"scene.{frame_id:06d}.lidar_{field}.npz", buffer.getvalue())


def read_control(path, **kwargs):
    return load_prepared_lidar_video_3ch(
        path,
        min_source_frame_id=0,
        max_source_frame_id=6,
        expected_clip_key="scene",
        with_intensity=False,
        range_projection=V1_TRANSFER_RANGE_PROJECTION,
        **kwargs,
    )


def replace_metadata(path, metadata, *, name="scene.lidar_metadata.json", copies=1):
    replacement = path.with_suffix(".rewritten.tar")
    with tarfile.open(path) as source, tarfile.open(replacement, "w") as target:
        for member in source.getmembers():
            if not member.name.endswith(".lidar_metadata.json"):
                target.addfile(member, source.extractfile(member))
        if metadata is not None:
            payload = json.dumps(metadata).encode()
            for _ in range(copies):
                add_member(target, name, payload)
    replacement.replace(path)


@pytest.mark.parametrize("width", [1800, 3600])
@pytest.mark.parametrize("as_bytes", [False, True])
def test_prepared_archive_preserves_frames_and_projection(tmp_path, width, as_bytes):
    ranges = np.zeros((3, 128, width), dtype=np.float32)
    ranges[0, 64, width // 2] = 25.0
    ranges[1, 10, 0] = 12.0
    if width == 3600:
        ranges[0, 64, width // 2 + 1] = 30.0
    path = tmp_path / "control.tar"
    write_scene(path, [0, 3, 6], ranges)
    source = path.read_bytes() if as_bytes else path
    actual, frame_ids = read_control(source, max_frames_per_chunk=1)
    assert frame_ids == [0, 3, 6]
    assert actual.shape == (3, 3, 128, 1800)
    assert actual[0, 0, 64, 900].item() == 25.0
    assert actual[0, 0, 64, 450].item() == 0.0
    assert not actual[:, 2].any()

    padded, _ = load_prepared_lidar_video_3ch(
        source,
        min_source_frame_id=0,
        max_source_frame_id=6,
        with_intensity=False,
        range_projection=V1P2_TRANSFER_RANGE_PROJECTION,
        prepend_first_frame=True,
        max_frames_per_chunk=1,
    )
    assert padded.shape == (3, 4, 128, 1808)
    np.testing.assert_array_equal(padded[:, 0, :, 4:-4], actual[:, 0])
    np.testing.assert_array_equal(padded[:, 1:, :, 4:-4], actual)
    assert V1_TRANSFER_RANGE_PROJECTION.native_width == 3600  # No mutation of model config.


@pytest.mark.parametrize("width", [1800, 3600])
def test_intensity_follows_nearest_return(tmp_path, width):
    ranges = np.zeros((1, 128, width), dtype=np.float32)
    intensities = np.zeros_like(ranges)
    ranges[0, 64, width // 2] = 25.0
    intensities[0, 64, width // 2] = 0.25
    if width == 3600:
        ranges[0, 64, width // 2 + 1] = 30.0
        intensities[0, 64, width // 2 + 1] = 0.75
    path = tmp_path / "measured.tar"
    write_scene(path, [0], ranges, intensities)
    actual, _ = load_prepared_lidar_video_3ch(
        path,
        min_source_frame_id=0,
        max_source_frame_id=0,
        range_projection=V1_TRANSFER_RANGE_PROJECTION,
    )
    np.testing.assert_array_equal(actual[:, 0, 64, 900], [25.0, 0.25, 1.0])


def test_unversioned_3600_archive_remains_compatible(tmp_path):
    ranges = np.zeros((1, 128, 3600), dtype=np.float32)
    ranges[0, 64, 1800] = 25.0
    path = tmp_path / "legacy.tar"
    write_scene(path, [0], ranges)
    expected, _ = read_control(path)
    replace_metadata(path, None)
    actual, _ = read_control(path)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(load_lidar_frames(path), ranges)
    legacy, _, ids = load_prepared_range_video(path, min_source_frame_id=0, max_source_frame_id=0)
    assert legacy.shape == (1, 1, 128, 1024)
    assert ids == [0]


@pytest.mark.parametrize(
    "metadata",
    [
        [],
        {},
        {"format_version": 3, "n_rows": 128, "n_columns": 1800},
        {"format_version": 2, "n_rows": 64, "n_columns": 1800},
        {"format_version": 2, "n_rows": 128, "n_columns": "1800"},
        {"format_version": 2, "n_rows": 128, "n_columns": 900},
    ],
)
def test_invalid_metadata_is_not_treated_as_legacy(tmp_path, metadata):
    path = tmp_path / "bad.tar"
    write_scene(path, [0], np.ones((1, 128, 1800)))
    replace_metadata(path, metadata)
    with pytest.raises(ValueError, match="metadata"):
        read_control(path)


@pytest.mark.parametrize("name,copies", [("other.lidar_metadata.json", 1), ("scene.lidar_metadata.json", 2)])
def test_metadata_must_uniquely_match_clip(tmp_path, name, copies):
    path = tmp_path / "bad.tar"
    write_scene(path, [0], np.ones((1, 128, 1800)))
    replace_metadata(path, {"format_version": 2, "n_rows": 128, "n_columns": 1800}, name=name, copies=copies)
    with pytest.raises(ValueError, match="metadata"):
        read_control(path)


def test_coordinates_must_fit_declared_width(tmp_path):
    path = tmp_path / "bad.tar"
    ranges = np.zeros((1, 128, 3600))
    ranges[0, 64, 2700] = 25.0
    write_scene(path, [0], ranges)
    replace_metadata(path, {"format_version": 2, "n_rows": 128, "n_columns": 1800})
    with pytest.raises(ValueError, match="columns"):
        read_control(path)


def test_1800_archive_rejects_incompatible_legacy_paths(tmp_path):
    path = tmp_path / "control.tar"
    write_scene(path, [0], np.ones((1, 128, 1800)))
    with pytest.raises(ValueError, match="legacy reader"):
        load_lidar_frames(path)
    with pytest.raises(ValueError, match="legacy reader"):
        load_prepared_range_video(path, min_source_frame_id=0, max_source_frame_id=0)
    with pytest.raises(ValueError, match="divisor"):
        load_prepared_lidar_video_3ch(
            path,
            min_source_frame_id=0,
            max_source_frame_id=0,
            range_projection=V0_TRANSFER_RANGE_PROJECTION,
        )
