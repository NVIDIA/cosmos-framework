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

"""Clip selection, drive-level split and the cached-latent window dataset.

Cache layout (written by the tokenizer-side ``cache_latents.py``; one directory per candidate):

    <cache>/manifest.json            {"format": FORMAT, "latent_shape": [C, H, W], "clips": [record, ...], ...}
    <cache>/latents/<clip>.npy       float16 [N, C, H, W], normalised posterior mean, one scan per row

A clip record holds ``clip``, ``drive``, ``split`` (``train``/``test``), ``file`` (relative), ``start_index``,
``scan_ids``, ``doppler_ambiguity`` and ``ego_speed_mps`` (one per cached scan). Selection, split, scan
offsets and test windows are pure functions of the clip list, so every candidate sees the same scans.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

FORMAT = "dit-proxy-latents-v1"


def drive_split(drive: str, test_fraction: float = 0.1) -> str:
    """Deterministic drive-level split from the sha1 of the drive id."""
    bucket = int(hashlib.sha1(drive.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if bucket < test_fraction else "train"


def select_clips(
    clips: Sequence[Mapping[str, Any]],
    train_clips_per_drive: int = 3,
    test_clips_per_drive: int = 1,
    test_fraction: float = 0.1,
) -> list[dict[str, Any]]:
    """Pick clips per drive (lowest sha1 of the clip key first) and tag each with its drive's split."""
    by_drive: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for clip in clips:
        by_drive[str(clip["drive"])].append(clip)
    chosen = []
    for drive in sorted(by_drive):
        split = drive_split(drive, test_fraction)
        limit = test_clips_per_drive if split == "test" else train_clips_per_drive
        ordered = sorted(by_drive[drive], key=lambda c: hashlib.sha1(str(c["key"]).encode()).hexdigest())
        for clip in ordered[:limit]:
            chosen.append(dict(clip) | {"split": split})
    return chosen


def scan_offset(key: str, available_scans: int, cached_scans: int) -> int:
    """Deterministic start index of the cached scan run inside a clip of ``available_scans`` scans."""
    room = available_scans - cached_scans
    if room < 0:
        raise ValueError(f"clip {key} has {available_scans} scans, fewer than the {cached_scans} to cache")
    return zlib.crc32(key.encode()) % (room + 1)


def window_starts(num_scans: int, window: int, count: int) -> list[int]:
    """``count`` evenly spaced, distinct window starts covering ``num_scans`` (evaluation windows)."""
    last = num_scans - window
    if last < 0:
        raise ValueError(f"{num_scans} scans cannot hold a {window}-scan window")
    if count == 1:
        return [last // 2]
    starts = sorted({round(i * last / (count - 1)) for i in range(count)})
    return starts


def load_manifest(cache: Path) -> dict[str, Any]:
    manifest = json.loads((Path(cache) / "manifest.json").read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError(f"{cache}: unsupported cache format {manifest.get('format')!r}")
    return manifest


def eval_windows(manifest: Mapping[str, Any], window: int, per_clip: int) -> list[dict[str, Any]]:
    """Deterministic test windows ``{clip, record_index, start}`` over the test split."""
    out = []
    for index, record in enumerate(manifest["clips"]):
        if record["split"] != "test":
            continue
        for start in window_starts(len(record["scan_ids"]), window, per_clip):
            out.append({"clip": record["clip"], "record_index": index, "start": start})
    return out


class LatentWindowDataset(Dataset):
    """All ``window``-scan windows of the cached clips of one split, as float32 ``[C, T, H, W]``.

    ``in_memory=True`` (default) reads every array into RAM once (float16); ``in_memory=False`` memory-maps
    them, so several ranks on a node share the OS page cache (what ``train.py`` uses unless ``--in-memory``).
    """

    def __init__(
        self, cache: Path, split: str, window: int, in_memory: bool = True, control: str | None = None
    ) -> None:
        """``control`` [proxy-map]: sub-directory of the cache (e.g. ``map``) holding ``<clip>.npy`` control latents aligned scan-for-scan
        with ``latents/<clip>.npy``; items are then ``(x, control)`` pairs."""
        self.cache = Path(cache)
        self.control = control
        self.manifest = load_manifest(self.cache)
        self.window = int(window)
        self.records = [r for r in self.manifest["clips"] if r["split"] == split]
        if not self.records:
            raise ValueError(f"{cache}: no clips in split {split!r}")
        shape = tuple(self.manifest["latent_shape"])
        self.arrays = []
        for record in self.records:
            array = np.load(self.cache / record["file"], mmap_mode=None if in_memory else "r")
            if array.ndim != 4 or tuple(array.shape[1:]) != shape or array.shape[0] != len(record["scan_ids"]):
                raise ValueError(f"{record['file']}: shape {array.shape} does not match the manifest")
            self.arrays.append(array)
        self.controls = []
        for record, array in zip(self.records, self.arrays, strict=True) if control else ():
            ctrl = np.load(self.cache / control / Path(record["file"]).name, mmap_mode=None if in_memory else "r")
            if ctrl.shape != array.shape:
                raise ValueError(f"{control}/{Path(record['file']).name}: shape {ctrl.shape} != latents {array.shape}")
            self.controls.append(ctrl)
        self.index = [
            (i, start) for i, array in enumerate(self.arrays) for start in range(array.shape[0] - self.window + 1)
        ]
        if not self.index:
            raise ValueError(f"no {window}-scan windows in split {split!r}")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        clip, start = self.index[item]
        window = np.asarray(self.arrays[clip][start : start + self.window], dtype=np.float32)  # [T, C, H, W]
        x = torch.from_numpy(window).permute(1, 0, 2, 3).contiguous()
        if not self.control:
            return x
        ctrl = np.asarray(self.controls[clip][start : start + self.window], dtype=np.float32)
        return x, torch.from_numpy(ctrl).permute(1, 0, 2, 3).contiguous()


def load_window(
    cache: Path, manifest: Mapping[str, Any], record_index: int, start: int, window: int, control: str | None = None
) -> torch.Tensor:
    """One window ``[C, T, H, W]`` float32 of a manifest record (``control``: from ``<cache>/<control>/`` instead) ."""
    record = manifest["clips"][record_index]
    path = Path(cache) / record["file"] if control is None else Path(cache) / control / Path(record["file"]).name
    array = np.load(path, mmap_mode="r")
    return (
        torch.from_numpy(np.asarray(array[start : start + window], dtype=np.float32)).permute(1, 0, 2, 3).contiguous()
    )
