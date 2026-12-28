# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.callbacks.sampled_media_recorder import SampledMediaRecorder

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _sample_record(iteration: int, caption: str | None = None) -> dict[str, object]:
    return {
        "recorded_at": "2026-07-03T00:00:00+00:00",
        "run_id": "run",
        "restart_attempt": 0,
        "job_name": "job",
        "iteration": iteration,
        "batch_index": iteration,
        "sample_index": 0,
        "rank": 0,
        "media_type": "video",
        "dataset_name": "video_256",
        "source_stream": "video_256",
        "source_dataset_name": "source",
        "source_id": "",
        "sample_id": f"video-{iteration}",
        "media_url": f"s3://bucket/video-{iteration}.mp4",
        "caption": caption,
        "conversation": "",
        "media_items": "[]",
    }


@pytest.mark.parametrize("restart_count", [None, "0", "1"])
def test_extract_records_from_consumed_image_batch(monkeypatch: pytest.MonkeyPatch, restart_count: str | None) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    if restart_count is None:
        monkeypatch.delenv("TORCHELASTIC_RESTART_COUNT", raising=False)
    else:
        monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", restart_count)
    callback = SampledMediaRecorder(enabled=True, output_uri="/tmp/samples.lance")
    callback.config = SimpleNamespace(job=SimpleNamespace(name="test_experiment"))
    batch = {
        "images": [object(), object()],
        "__key__": ["image-a", "image-b"],
        "__url__": ["s3r:profile//bucket/a:0-10", "s3r:profile//bucket/b:10-20"],
        "dataset_name": ["images", "images"],
        "source_dataset_name": ["source-a", "source-b"],
    }

    records = callback._extract_records(batch, iteration=7, rank=3)

    assert [record["sample_id"] for record in records] == ["image-a", "image-b"]
    assert [record["media_type"] for record in records] == ["image", "image"]
    assert [record["source_dataset_name"] for record in records] == ["source-a", "source-b"]
    assert [record["source_stream"] for record in records] == ["images", "images"]
    assert all(record["run_id"] == "12345" for record in records)
    assert all(record["restart_attempt"] == int(restart_count or "0") for record in records)
    assert all(record["iteration"] == 7 for record in records)
    assert all(record["rank"] == 3 for record in records)


def test_extract_records_preserves_token_mixed_source_stream() -> None:
    callback = SampledMediaRecorder(enabled=True, output_uri="/tmp/samples.lance")
    batch = {
        "__key__": ["sample-a"],
        "dataset_name": ["transfer_rgb"],
        "task_family": ["transfer_depth_single_view_720"],
    }

    records = callback._extract_records(batch, iteration=7, rank=3)

    assert records[0]["dataset_name"] == "transfer_rgb"
    assert records[0]["source_stream"] == "transfer_depth_single_view_720"


def test_extract_records_prefers_action_fingerprint() -> None:
    callback = SampledMediaRecorder(enabled=True, output_uri="/tmp/samples.lance")
    callback.config = SimpleNamespace(job=SimpleNamespace(name="test_experiment"))
    batch = {
        "video": [object(), object()],
        "__key__": ["legacy-a", "legacy-b"],
        "action_sample_fingerprint": [
            "libero_10:v4:idx0:row5:start0:rank0",
            "robomind_franka:v4:idx2:row7:start2:rank1",
        ],
        "dataset_name": ["action_data", "action_data"],
        "source_dataset_name": ["libero_10", "robomind_franka"],
        "action_sample_caption_mode": ["short", "dense"],
    }

    records = callback._extract_records(batch, iteration=12, rank=0)

    assert [record["sample_id"] for record in records] == [
        "libero_10:v4:idx0:row5:start0:rank0",
        "robomind_franka:v4:idx2:row7:start2:rank1",
    ]
    assert [record["source_dataset_name"] for record in records] == ["libero_10", "robomind_franka"]
    assert [record["caption_mode"] for record in records] == ["short", "dense"]


def test_extract_records_accepts_action_fingerprint_without_legacy_key() -> None:
    callback = SampledMediaRecorder(enabled=True, output_uri="/tmp/samples.lance")
    callback.config = SimpleNamespace(job=SimpleNamespace(name="test_experiment"))
    batch = {
        "video": [object()],
        "action_sample_fingerprint": ["robomind_franka:v4:idx2:row7:start2:rank1"],
        "dataset_name": ["action_data"],
        "source_dataset_name": ["robomind_franka"],
    }

    records = callback._extract_records(batch, iteration=12, rank=1)

    assert [record["sample_id"] for record in records] == ["robomind_franka:v4:idx2:row7:start2:rank1"]
    assert records[0]["rank"] == 1


def test_media_type_accepts_batched_tensors() -> None:
    images = torch.empty(2, 3, 16, 16)  # [B,C,H,W]
    video = torch.empty(2, 3, 4, 16, 16)  # [B,C,T,H,W]

    assert SampledMediaRecorder._media_type({"images": images}) == "image"
    assert SampledMediaRecorder._media_type({"video": video}) == "video"
    assert SampledMediaRecorder._media_type({"images": images, "video": video}) == "image_video"
    assert SampledMediaRecorder._media_type({}) == "unknown"


def test_extract_records_from_vlm_conversation_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "54321")
    callback = SampledMediaRecorder(enabled=True, output_uri="/tmp/samples.lance")
    callback.config = SimpleNamespace(job=SimpleNamespace(name="vlm_experiment"))
    first_media = {
        "media_key": "front.jpg",
        "media_type": "image",
        "mime_type": "image/jpeg",
        "relative_path": "media/front.jpg",
        "media_url": "s3r://bucket/media.tar:512-17",
    }
    second_media = {
        "media_key": "clip.mp4",
        "media_type": "video",
        "mime_type": "video/mp4",
        "relative_path": "media/clip.mp4",
        "media_url": "s3r://bucket/media.tar:1024-23",
    }
    batch = {
        "__key__": ["conv-a", "conv-b"],
        "__url__": ["s3://bucket/a.tar", "s3://bucket/b.tar"],
        "dialog_str": ["user: describe the image", "user: describe the video"],
        "media_type": ["image", "video"],
        "raw_image": [[torch.empty(3, 1, 16, 16)], []],  # each image: [C,T,H,W]
        "raw_video": [[], [torch.empty(3, 4, 16, 16)]],  # each video: [C,T,H,W]
        "sample_browser_media": [[first_media], [second_media]],
        "source_dataset_name": ["dataset-a", "dataset-b"],
        "source_id": ["source-a", "source-b"],
    }

    records = callback._extract_records(batch, iteration=11, rank=7)

    assert [record["media_type"] for record in records] == ["image", "video"]
    assert [record["dataset_name"] for record in records] == ["dataset-a", "dataset-b"]
    assert [record["source_id"] for record in records] == ["source-a", "source-b"]
    assert [record["media_url"] for record in records] == [first_media["media_url"], second_media["media_url"]]
    assert json.loads(records[0]["media_items"]) == [first_media]
    assert records[1]["conversation"] == "user: describe the video"


def test_extract_records_preserves_repeated_sample_occurrences() -> None:
    callback = SampledMediaRecorder(enabled=True, output_uri="/tmp/samples.lance")
    callback.config = SimpleNamespace(job=SimpleNamespace(name="test_experiment"))
    batch = {
        "video": [object(), object()],
        "__key__": ["video-a", "video-a"],
        "__url__": ["s3://bucket/video-a.mp4", "s3://bucket/video-a.mp4"],
        "dataset_name": ["video_480", "video_480"],
        "source_dataset_name": ["source", "source"],
    }

    records = callback._extract_records(batch, iteration=9, rank=0)

    assert [record["sample_id"] for record in records] == ["video-a", "video-a"]
    assert [record["sample_index"] for record in records] == [0, 1]


@pytest.mark.parametrize(
    ("captions", "expected"),
    [
        (None, [None, None]),
        ([None, "recorded caption"], [None, "recorded caption"]),
    ],
)
def test_extract_records_preserves_missing_captions_as_null(
    captions: list[str | None] | None, expected: list[str | None]
) -> None:
    callback = SampledMediaRecorder(enabled=True, output_uri="/tmp/samples.lance", record_caption=True)
    batch = {
        "video": [object(), object()],
        "__key__": ["video-a", "video-b"],
        "ai_caption": captions,
    }

    records = callback._extract_records(batch, iteration=9, rank=0)

    assert [record["caption"] for record in records] == expected


def test_local_lance_append_without_cosmos_sila(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lance = pytest.importorskip("lance")
    monkeypatch.setitem(sys.modules, "cosmos_sila", None)
    output_uri = str(tmp_path / "samples.lance")
    callback = SampledMediaRecorder(
        enabled=True,
        output_uri=output_uri,
    )
    records = [_sample_record(iteration) for iteration in (1, 2)]

    callback._write_lance_records(records[:1])
    callback._write_lance_records(records[1:])

    assert lance.dataset(output_uri).count_rows() == 2


def test_local_lance_append_upgrades_legacy_table_metadata_only(tmp_path: Path) -> None:
    lance = pytest.importorskip("lance")
    pa = pytest.importorskip("pyarrow")
    output_uri = str(tmp_path / "samples.lance")
    callback = SampledMediaRecorder(enabled=True, output_uri=output_uri)
    missing_fields = {"restart_attempt", "source_stream", "source_id", "conversation", "media_items"}
    legacy_schema = pa.schema([field for field in callback._table_schema() if field.name not in missing_fields])
    legacy_table = pa.Table.from_pylist([_sample_record(1)], schema=legacy_schema)
    lance.write_dataset(legacy_table, output_uri, mode="create")
    data_files_before = lance.dataset(output_uri).get_fragments()[0].data_files()

    callback._write_lance_records([_sample_record(2, caption="recorded caption")])

    upgraded = lance.dataset(output_uri)
    assert upgraded.get_fragments()[0].data_files() == data_files_before
    assert set(upgraded.schema.names) == set(callback._table_schema().names)
    assert upgraded.to_table(columns=["caption"])["caption"].to_pylist() == [None, "recorded caption"]
    assert upgraded.to_table(columns=["source_id"])["source_id"].to_pylist() == [None, ""]
    assert upgraded.to_table(columns=["source_stream"])["source_stream"].to_pylist() == [None, "video_256"]

    # Replayed samples keep the same job and position but retain their attempt identity.
    replayed = _sample_record(2, caption="recorded caption")
    replayed["restart_attempt"] = 1
    callback._write_lance_records([replayed])
    rows = lance.dataset(output_uri).to_table(columns=["run_id", "iteration", "restart_attempt"]).to_pylist()
    assert rows == [
        {"run_id": "run", "iteration": 1, "restart_attempt": None},
        {"run_id": "run", "iteration": 2, "restart_attempt": 0},
        {"run_id": "run", "iteration": 2, "restart_attempt": 1},
    ]
