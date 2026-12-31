# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch.utils.data import Dataset

from cosmos_framework.datasets.generator.action.unified_dataset import dataset_entry, wrap_dataset


class _Clips(Dataset):
    """Map-style stand-in that yields one 480x640 clip, which auto-detects as the 480 tier."""

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "video": torch.zeros(3, 5, 480, 640, dtype=torch.uint8),
            "action": torch.zeros(4, 7),
            "mode": "wam",
            "ai_caption": "pick up the cup",
            "conditioning_fps": torch.tensor(10),
            "viewpoint": "wrist_view",
        }

    def get_action_normalizer(self, _sample: dict[str, Any] | None = None) -> None:
        return None


@pytest.mark.L0
@pytest.mark.CPU
def test_wrap_dataset_resolution_is_the_fallback_for_entries_without_one() -> None:
    """The ``resolution`` argument applies to every entry that does not set its own."""
    wrapped = wrap_dataset(
        [
            dataset_entry("inherits", _Clips()),
            dataset_entry("overrides", _Clips(), resolution="480"),
        ],
        resolution="256",
    )

    assert [entry["resolution"] for entry in wrapped._datasets] == ["256", "480"]


@pytest.mark.L0
@pytest.mark.CPU
def test_wrap_dataset_resolution_reaches_the_transform() -> None:
    """A single dataset wrapped with ``resolution="256"`` is resized to that tier, not auto-detected."""
    sample = next(iter(wrap_dataset(_Clips(), resolution="256")))

    assert sample["video"].shape[-2:] == (256, 320)


@pytest.mark.L0
@pytest.mark.CPU
def test_wrap_dataset_rejects_unknown_fallback_resolution() -> None:
    with pytest.raises(ValueError, match="not found in VIDEO_RES_SIZE_INFO"):
        wrap_dataset(_Clips(), resolution="999")
