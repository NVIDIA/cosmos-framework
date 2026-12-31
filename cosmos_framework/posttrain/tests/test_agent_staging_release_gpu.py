# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Released CUDA staging no longer occupies another process's share of the card."""

import pytest
import torch

from cosmos_framework.posttrain.roles.rollout.serving.weights import PackedStaging
from cosmos_framework.posttrain.tests.helpers.agent_staging_memory import (
    release_after_real_import,
    release_mover_after_real_import,
)

pytestmark = [pytest.mark.L1, pytest.mark.GPU]


def test_released_staging_is_available_to_another_process() -> None:
    report = release_after_real_import(PackedStaging())
    assert report["allocated_after"] < 1 << 20, report
    assert report["reserved_growth"] < 64 << 20, report
    assert report["device_free_drop"] < 128 << 20, report


def test_staging_is_released_when_expandable_segments_are_configured() -> None:
    """On GB200 torch exports an expandable segment as a fabric handle it then cannot unmap at empty_cache."""
    prior = torch._C._accelerator_getAllocatorSettings()
    torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
    try:
        report = release_after_real_import(PackedStaging())
        assert report["allocated_after"] < 1 << 20, report
    finally:
        # A settings string keeps the options it omits: turn expandable segments off, then replay the original.
        torch._C._accelerator_setAllocatorSettings("expandable_segments:False")
        if prior:
            torch._C._accelerator_setAllocatorSettings(prior)


def test_ipc_release_returns_live_transport_storage_to_the_producer() -> None:
    retained = release_mover_after_real_import(False)
    released = release_mover_after_real_import(True)
    assert retained["live_growth_after_release"] >= retained["capacity"], retained
    assert released["live_growth_after_release"] < 1 << 20, released
