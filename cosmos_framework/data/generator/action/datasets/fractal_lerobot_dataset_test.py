# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cosmos_framework.data.generator.action.datasets.fractal_lerobot_dataset import (
    _SKIPPED_EPISODE_IDS,
    FractalLeRobotDataset,
)


def _write_fractal_dataset(root: Path, episode_ids: list[int], frames_per_episode: int) -> None:
    """Write the LeRobot metadata and frame table that construction reads; no video is needed."""
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"fps": 3}))
    pd.DataFrame({"task_index": [0], "task": ["pick up the can"]}).to_parquet(root / "meta" / "tasks.parquet")

    episodes = [{"episode_index": episode_id, "length": frames_per_episode} for episode_id in episode_ids]
    rows = [
        {
            "episode_index": episode_id,
            "frame_index": frame,
            "timestamp": frame / 3.0,
            "index": episode_position * frames_per_episode + frame,
            "task_index": 0,
            "observation.state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "action": [0.0] * 7,
        }
        for episode_position, episode_id in enumerate(episode_ids)
        for frame in range(frames_per_episode)
    ]
    pq.write_table(pa.Table.from_pylist(episodes), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.Table.from_pylist(rows), root / "data" / "chunk-000" / "file-000.parquet")


@pytest.mark.L0
@pytest.mark.CPU
def test_construction_drops_skipped_episodes(tmp_path: Path) -> None:
    """Construction filters the base class's lazy frame table instead of assigning to it."""
    skipped = min(_SKIPPED_EPISODE_IDS)
    _write_fractal_dataset(tmp_path, [skipped - 1, skipped, skipped + 1], frames_per_episode=20)

    dataset = FractalLeRobotDataset(root=str(tmp_path))

    assert {int(row["episode_index"]) for row in dataset._rows} == {skipped - 1, skipped + 1}
    assert len(dataset._rows) == 40
