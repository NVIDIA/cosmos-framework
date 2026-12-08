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

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.data import (
    LatentWindowDataset,
    drive_split,
    eval_windows,
    load_manifest,
    load_window,
    scan_offset,
    select_clips,
    window_starts,
)
from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.testing import write_cache


@pytest.mark.L0
@pytest.mark.CPU
def test_split_and_selection_are_deterministic() -> None:
    drives = [f"d{i:04d}" for i in range(2000)]
    fraction = sum(drive_split(d) == "test" for d in drives) / len(drives)
    assert 0.07 < fraction < 0.13
    assert [drive_split(d) for d in drives[:50]] == [drive_split(d) for d in drives[:50]]
    clips = [{"drive": d, "key": f"{d}_{k}"} for d in drives[:200] for k in range(5)]
    chosen = select_clips(clips, train_clips_per_drive=3, test_clips_per_drive=1)
    per_drive: dict[str, int] = {}
    for c in chosen:
        per_drive[c["drive"]] = per_drive.get(c["drive"], 0) + 1
        assert c["split"] == drive_split(c["drive"])
    assert all(n == (1 if drive_split(d) == "test" else 3) for d, n in per_drive.items())
    assert select_clips(list(reversed(clips))) == select_clips(clips)


@pytest.mark.L0
@pytest.mark.CPU
def test_offsets_and_window_starts() -> None:
    assert scan_offset("k", 40, 40) == 0
    assert all(0 <= scan_offset(f"k{i}", 232, 40) <= 192 for i in range(100))
    with pytest.raises(ValueError):
        scan_offset("k", 30, 40)
    assert window_starts(40, 12, 4) == [0, 9, 19, 28]
    assert window_starts(12, 12, 4) == [0]
    assert window_starts(40, 12, 1) == [14]


@pytest.mark.L0
@pytest.mark.CPU
def test_window_dataset_and_eval_windows(tmp_path: Path) -> None:
    cache = write_cache(tmp_path / "cache", ["train", "test", "train"], scans=20, shape=(4, 8, 8))
    dataset = LatentWindowDataset(cache, "train", window=12, in_memory=False)
    assert len(dataset) == 2 * 9
    item = dataset[10]  # clip 2, start 1
    expected = np.load(cache / "latents" / "clip-002.npy")[1:13].astype(np.float32)
    assert item.shape == (4, 12, 8, 8) and torch.equal(item, torch.from_numpy(expected).permute(1, 0, 2, 3))
    manifest = load_manifest(cache)
    windows = eval_windows(manifest, window=12, per_clip=3)
    assert [(w["clip"], w["start"]) for w in windows] == [("clip-001", 0), ("clip-001", 4), ("clip-001", 8)]
    window = load_window(cache, manifest, windows[1]["record_index"], 4, 12)
    expected = np.load(cache / "latents" / "clip-001.npy")[4:16].astype(np.float32)
    assert torch.equal(window, torch.from_numpy(expected).permute(1, 0, 2, 3))
