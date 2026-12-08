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

"""Shared no-replacement sampling operations for Lance and WebDataset."""

import math
import random
from collections.abc import Iterator

import numpy as np


def weighted_no_replace_parts(items: list | np.ndarray, weight: float, seed: int) -> Iterator[list | np.ndarray]:
    """Shuffle the supplied scratch once and yield whole repeats plus a fixed prefix.

    Full repeats share the supplied storage; consume each part before reusing it.
    The fractional subset depends only on the input order and seed, not the epoch.
    """
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(f"weight must be finite and non-negative, got {weight}.")
    random.Random(seed).shuffle(items)
    whole, decimal = divmod(weight, 1)
    for _ in range(int(whole)):
        yield items
    fractional_count = int(decimal * len(items))
    if fractional_count:
        yield items[:fractional_count]


def shuffle_no_replace_epoch(items: list | np.ndarray, seed: int, epoch: int) -> None:
    """Shuffle an expanded epoch in place with the WDS Python RNG contract."""
    random.Random(seed + epoch).shuffle(items)


def split_no_replace_items(
    items: list | np.ndarray, val_split_ratio: float, split: str, seed: int = 2014
) -> list | np.ndarray:
    """Partition source units before weighting with fixed, complementary membership."""
    if not 0 <= val_split_ratio <= 1 or split not in ("train", "val"):
        raise ValueError("Require val_split_ratio in [0, 1] and split='train' or 'val'")
    random.Random(seed).shuffle(items)
    boundary = len(items) - int(len(items) * val_split_ratio)
    return items[:boundary] if split == "train" else items[boundary:]


def no_replace_worker_bounds(length: int, slot: int, total_slots: int) -> tuple[int, int]:
    """Return an equal contiguous worker slice, dropping only the global tail."""
    if total_slots < 1:
        raise ValueError(f"total_slots must be at least 1, got {total_slots}.")
    if slot < 0 or slot >= total_slots:
        raise ValueError(f"slot must satisfy 0 <= slot < total_slots, got slot={slot}, total_slots={total_slots}.")
    if length < total_slots:
        raise ValueError(f"not enough items: length={length}, total_slots={total_slots}.")
    chunk_size = length // total_slots
    start = chunk_size * slot
    return start, start + chunk_size
