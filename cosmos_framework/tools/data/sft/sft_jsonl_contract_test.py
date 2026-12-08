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
"""Producer ↔ consumer contract for the SFT JSONL (retirement row 7): one row from each producer is read back by the framework's
SFT loaders' metadata reader (sft_dataset._load_sft_metadata_from_s3 on a local path, _flatten_metadata_by_window), and the
fields the loaders index (sft_dataset.py / transfer_sft_dataset.py) are present with the loaders' types."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cosmos_framework.datasets.generator.local_datasets import sft_dataset
from cosmos_framework.tools.data.sft import captions_to_sft_jsonl, curator_to_sft_jsonl

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

#: what the loaders read: sft_dataset.py process_one_sample / _load_sft_metadata_from_s3, transfer_sft_dataset.py (+ control_path)
_RECORD_KEYS = {"uuid": str, "duration": float, "width": int, "height": int, "vision_path": str, "t2w_windows": list}
_WINDOW_KEYS = {"start_frame": int, "end_frame": int, "temporal_interval": int}


def _check_row(row: dict, *, caption_key: str) -> None:
    for key, kind in _RECORD_KEYS.items():
        assert key in row and isinstance(row[key], kind), (key, row.get(key))
    assert row["t2w_windows"], "a row needs at least one window"
    for window in row["t2w_windows"]:
        for key, kind in _WINDOW_KEYS.items():
            assert key in window and isinstance(window[key], kind), (key, window.get(key))
        assert isinstance(window[caption_key], str) and window[caption_key]
        assert window["end_frame"] >= window["start_frame"]


def _read_back(jsonl: Path, *, min_frames: int) -> list[dict]:
    """The loaders' reader on the local file (no S3 client needed for a local path), then the per-window flattening."""
    records = sft_dataset._load_sft_metadata_from_s3(None, str(jsonl), min_frames=min_frames)
    return sft_dataset._flatten_metadata_by_window(records)


def test_captions_to_sft_jsonl_rows_are_read_by_the_sft_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captions, videos, out = tmp_path / "captions", tmp_path / "videos", tmp_path / "out" / "sft.jsonl"
    (captions / "clip_a").mkdir(parents=True)
    (captions / "clip_a" / "caption.txt").write_text("A robot arm picks a pear.\n")
    videos.mkdir()
    (videos / "clip_a.mp4").write_bytes(b"not a real video")
    meta = {"fps": 30.0, "duration": 4.0, "width": 1280, "height": 720, "total_frames": 120}
    monkeypatch.setattr(
        captions_to_sft_jsonl, "_get_video_metadata", lambda path: dict(meta)
    )  # ffprobe stays out of the test
    captions_to_sft_jsonl.main(captions, videos, out, caption_key="caption")
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1
    _check_row(rows[0], caption_key="caption")
    assert rows[0]["uuid"] == "clip_a" and rows[0]["vision_path"] == "videos/clip_a.mp4"
    assert rows[0]["t2w_windows"][0] == {
        "start_frame": 0,
        "end_frame": 119,
        "temporal_interval": 1,
        "caption": "A robot arm picks a pear.",
    }
    flat = _read_back(out, min_frames=61)
    assert len(flat) == 1 and flat[0]["uuid"] == "clip_a_w0" and flat[0]["t2w_windows"] == rows[0]["t2w_windows"]
    assert flat[0]["vision_path"] == str(
        out.parent / "videos/clip_a.mp4"
    )  # relative paths resolve against the JSONL's directory


def test_curator_to_sft_jsonl_rows_are_read_by_the_sft_loaders(tmp_path: Path) -> None:
    record = {
        "span_uuid": "span-1",
        "clip_location": "clips/span-1.mp4",
        "width": 1920,
        "height": 1080,
        "num_frames": 300,
        "framerate": 30.0,
        "windows": [
            {"start_frame": 0, "end_frame": 149, "qwen_caption": "First half."},
            {"start_frame": 150, "end_frame": 299, "qwen_caption": "Second half."},
            {"start_frame": 0, "end_frame": 10, "qwen_caption": "Too short."},
        ],
    }
    row, reason = curator_to_sft_jsonl._build_sft_row(
        record,
        caption_model="qwen",
        enhanced_caption_model=None,
        min_short_edge=0,
        min_window_frames=curator_to_sft_jsonl.MIN_WINDOW_FRAMES,
        max_duration_s=curator_to_sft_jsonl.MAX_VIDEO_DURATION_S,
        temporal_interval=curator_to_sft_jsonl.DEFAULT_TEMPORAL_INTERVAL,
    )
    assert reason is None and row is not None
    _check_row(row, caption_key="caption")
    assert isinstance(row["nb_frames"], int) and isinstance(row["framerate"], float)  # the loaders' optional keys
    assert len(row["t2w_windows"]) == 2  # the 11-frame window is dropped by the producer's own floor
    out = tmp_path / "curated" / "sft.jsonl"
    out.parent.mkdir()
    out.write_text(json.dumps(row) + "\n")
    flat = _read_back(out, min_frames=61)
    assert [entry["uuid"] for entry in flat] == ["span-1_w0", "span-1_w1"]
    assert all(len(entry["t2w_windows"]) == 1 for entry in flat)
    assert (
        flat[0]["t2w_windows"][0]["caption"] == "First half." and flat[1]["t2w_windows"][0]["caption"] == "Second half."
    )
    # the Transfer loader's extra fields (transfer_sft_dataset.py reads control_path per record)
    control_root = tmp_path / "controls"
    control_root.mkdir()
    (control_root / "span-1.mp4").write_bytes(b"depth")  # _find_control_path order 1: {root}/{uuid}.mp4
    transfer_row, reason = curator_to_sft_jsonl._build_sft_row(
        record,
        caption_model="qwen",
        enhanced_caption_model=None,
        min_short_edge=0,
        min_window_frames=curator_to_sft_jsonl.MIN_WINDOW_FRAMES,
        max_duration_s=curator_to_sft_jsonl.MAX_VIDEO_DURATION_S,
        temporal_interval=curator_to_sft_jsonl.DEFAULT_TEMPORAL_INTERVAL,
        control_type="depth",
        control_path_root=control_root,
    )
    assert reason is None and transfer_row is not None
    assert transfer_row["control_type"] == "depth" and isinstance(transfer_row["control_path"], str)
