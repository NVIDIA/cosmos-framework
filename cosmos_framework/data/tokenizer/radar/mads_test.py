# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

from __future__ import annotations  # noqa: I001

import io
import json
import tarfile

import pytest
from cosmos_framework.data.tokenizer.radar.mads import (
    OUTPUT_CURATED_RADAR_BEV_KEY,
    OUTPUT_RADAR_BEV_PREFIX,
    OUTPUT_RADAR_BEV_PREFIX_LEGACY,
    build_output_shard,
    build_radar_bev_wdinfo,
    load_front_camera_timestamps_from_bytes,
)
from cosmos_framework.datasets.generator.multiview.multiview_data_source import (
    get_multiview_dataset_key_tar_paths,
    mads_v1_radar_bev_dataset_catalog,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_radar_catalog_uses_completed_shard_snapshot() -> None:
    path = "wdinfo/radar-completed.jsonl"

    catalog = mads_v1_radar_bev_dataset_catalog(path)

    assert catalog["mads_large_v1"]["__webdataset_videos_s__"] == [path]


@pytest.mark.L0
@pytest.mark.CPU
def test_radar_wdinfo_resolves_processed_modality_shard() -> None:
    reference = {
        "data_keys": ["metas_camera_front_wide_120fov"],
        "data_list": ["part_000000/000000.tar"],
        "chunk_size": 1000,
    }
    output_root = (
        "gs://example-bucket/example-dataset/v1/"
        "Germany_20s/resolution_1080/aspect_ratio_16_9/frames_10_30/"
        "radar_processed/front_radar_ars620"
    )

    wdinfo = build_radar_bev_wdinfo(reference, output_root=output_root)

    assert wdinfo["root"] == ("example-dataset/v1/Germany_20s/resolution_1080/aspect_ratio_16_9/frames_10_30")
    assert wdinfo["data_keys"] == ["radar_processed/front_radar_ars620"]
    assert get_multiview_dataset_key_tar_paths(
        wdinfo["root"],
        wdinfo["data_list"][0],
        wdinfo["data_keys"],
    ) == [
        "example-dataset/v1/Germany_20s/resolution_1080/aspect_ratio_16_9/frames_10_30/"
        "radar_processed/front_radar_ars620/part_000000/000000.tar"
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_output_shard_marks_non_ars620_clips_missing() -> None:
    payload = build_output_shard(
        [("ars620-clip", b"inner-tar")],
        missing_clip_keys=["other-platform-clip"],
        clip_key_order=["ars620-clip", "other-platform-clip"],
    )

    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as archive:
        assert archive.getnames() == ["ars620-clip.tar", "other-platform-clip.missing"]
        assert archive.extractfile("ars620-clip.tar").read() == b"inner-tar"
        assert archive.getmember("other-platform-clip.missing").size == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_output_shard_interleaves_clips_in_the_source_order() -> None:
    """The loader pairs member *i* of every data key's tar into one sample.

    Grouping the rasterized clips ahead of the placeholders keeps each group
    internally ordered, so a shard can look correct while sitting at a
    different offset from its siblings for every clip after the first
    placeholder -- which pairs radar with another clip's frames and captions.
    """
    order = ["clip-a", "clip-b", "clip-c", "clip-d"]
    payload = build_output_shard(
        [("clip-a", b"a"), ("clip-c", b"c")],
        missing_clip_keys=["clip-b", "clip-d"],
        clip_key_order=order,
    )

    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as archive:
        assert [name.split(".")[0] for name in archive.getnames()] == order


@pytest.mark.L0
@pytest.mark.CPU
def test_output_shard_refuses_a_clip_the_source_order_omits() -> None:
    """Silently dropping the clip would leave the shard short and misaligned."""
    with pytest.raises(ValueError, match="clip_key_order is missing"):
        build_output_shard(
            [("clip-a", b"a")],
            missing_clip_keys=["clip-b"],
            clip_key_order=["clip-a"],
        )


def _timestamp_tar(frame_ids: list[int], *, period_us: float = 33_333.0) -> bytes:
    """A front_camera_timestamp clip tar holding one record per frame id."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for frame_id in frame_ids:
            record = json.dumps(
                {
                    "start_microseconds_system": 1_000_000.0 + frame_id * period_us,
                    "end_microseconds_system": 1_000_000.0 + (frame_id + 1) * period_us,
                }
            ).encode()
            info = tarfile.TarInfo(f"clip.{frame_id:06d}.start_end_timestamp.json")
            info.size = len(record)
            tar.addfile(info, io.BytesIO(record))
    return buffer.getvalue()


@pytest.mark.L0
@pytest.mark.CPU
def test_camera_timestamps_are_returned_in_frame_order() -> None:
    frame_ids, start_us, end_us = load_front_camera_timestamps_from_bytes(_timestamp_tar([2, 0, 1]))

    assert frame_ids == [0, 1, 2]
    assert start_us == sorted(start_us)
    assert len(end_us) == 3


@pytest.mark.L0
@pytest.mark.CPU
def test_camera_timestamps_reject_a_gap_in_the_frame_ids() -> None:
    """A gap silently renumbers every later frame.

    The bounds are consumed by position, so dropping frame 1 makes position 1
    hold frame 2's exposure and shifts the rest of the clip by 33 ms -- which
    still looks finite, ordered and strictly increasing downstream.
    """
    with pytest.raises(ValueError, match="not contiguous"):
        load_front_camera_timestamps_from_bytes(_timestamp_tar([0, 2, 3]))


@pytest.mark.L0
@pytest.mark.CPU
def test_curated_radar_key_stays_on_the_legacy_prefix() -> None:
    assert OUTPUT_CURATED_RADAR_BEV_KEY == OUTPUT_RADAR_BEV_PREFIX_LEGACY
    assert OUTPUT_CURATED_RADAR_BEV_KEY != OUTPUT_RADAR_BEV_PREFIX
