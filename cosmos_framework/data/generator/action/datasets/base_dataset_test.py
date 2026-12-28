# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from cosmos_framework.data.generator.action.datasets.bridge_orig_lerobot_dataset import BridgeOrigLeRobotDataset

_CHUNK_LENGTH = 16
_EPISODE_LENGTHS = (30, 30)
_FPS = 5.0


def _write_bridge_dataset(root: Path) -> None:
    """Write a two-episode Bridge frame table; episode ``e`` starts at x = e metres and moves 1 mm per frame."""
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"fps": _FPS}))
    tasks = pd.DataFrame({"task_index": [0, 1], "task": ["task of episode 0", "task of episode 1"]})
    tasks.to_parquet(root / "meta" / "tasks.parquet")

    episodes = [{"episode_index": episode_id, "length": length} for episode_id, length in enumerate(_EPISODE_LENGTHS)]
    rows: list[dict[str, Any]] = []
    for episode_id, length in enumerate(_EPISODE_LENGTHS):
        for frame in range(length):
            rows.append(
                {
                    "episode_index": episode_id,
                    "frame_index": frame,
                    "timestamp": frame / _FPS,
                    "index": len(rows),
                    "task_index": episode_id,
                    "observation.state": [episode_id + 0.001 * frame, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    "action": [0.0] * 6 + [1.0],
                }
            )
    pq.write_table(pa.Table.from_pylist(episodes), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.Table.from_pylist(rows), root / "data" / "chunk-000" / "file-000.parquet")


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("sample_stride", [1, 2])
def test_windows_stay_inside_one_episode(tmp_path: Path, sample_stride: int) -> None:
    """A sample never pairs one episode's video with another episode's states.

    The frame table is flat across episodes, so a window that starts in the last
    ``chunk_length`` frames of an episode has to be left out rather than run on
    into the next episode.
    """
    _write_bridge_dataset(tmp_path)
    dataset = BridgeOrigLeRobotDataset(
        root=str(tmp_path),
        chunk_length=_CHUNK_LENGTH,
        mode="forward_dynamics",
        action_normalization=None,
        sample_stride=sample_stride,
    )
    requests: list[tuple[int, list[dict[str, Any]]]] = []

    def record_video_request(episode: dict[str, Any], observation_rows: list[dict[str, Any]]) -> torch.Tensor:
        requests.append((int(episode["episode_index"]), observation_rows))
        return torch.zeros(len(observation_rows), 3, 4, 4)

    dataset._load_video = record_video_request  # No video files: record what would be decoded.

    assert len(dataset) == sum(len(range(0, length - _CHUNK_LENGTH, sample_stride)) for length in _EPISODE_LENGTHS)
    for idx in range(len(dataset)):
        item = dataset[idx]
        video_episode, observation_rows = requests[-1]
        assert len(observation_rows) == _CHUNK_LENGTH + 1
        assert {int(row["episode_index"]) for row in observation_rows} == {video_episode}
        assert item["ai_caption"] == f"task of episode {video_episode}"
        # A window that crossed into the other episode would contain a ~1 m step.
        assert item["action"][:, :3].norm(dim=-1).max().item() == pytest.approx(0.001, abs=1e-4)
    assert {video_episode for video_episode, _ in requests} == {0, 1}
