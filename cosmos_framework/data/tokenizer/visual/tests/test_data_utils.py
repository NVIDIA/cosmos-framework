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

from pathlib import Path

import numpy as np
import pytest
from pytest import MonkeyPatch

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


# ============================================================================
# Test: Data Utilities
# ============================================================================


def test_random_mix():
    """Test RandomMix dataset mixing."""
    from cosmos_framework.data.tokenizer.visual.data_utils import RandomMix

    # Create mock datasets
    class MockDataset:
        def __init__(self, name, size=100):
            self.data = [f"{name}_{i}" for i in range(size)]

        def __iter__(self):
            return iter(self.data)

    datasets = [MockDataset("a"), MockDataset("b"), MockDataset("c")]
    probs = [0.5, 0.3, 0.2]

    mixed = RandomMix(datasets, probs)

    # Get samples
    samples = list(mixed)
    assert len(samples) > 0, "Should get samples from RandomMix"

    # Check we got samples from different datasets
    prefixes = set(s.split("_")[0] for s in samples[:50])
    assert len(prefixes) > 1, f"Should sample from multiple datasets, got {prefixes}"

    print("test_random_mix PASSED!")


def test_select_frame_indices():
    """Test frame selection for video sampling."""
    from cosmos_framework.data.tokenizer.visual.data_utils import TestSampleMode, select_frame_indices

    # Test training mode
    indices, stride = select_frame_indices(
        is_training=True,
        num_frames_total=100,
        num_to_select=8,
        min_stride=1,
        max_stride=0,  # Auto-calculate
    )

    assert len(indices) == 8, f"Expected 8 frames, got {len(indices)}"
    assert indices.max() < 100, "Indices should be within video length"
    assert (np.diff(indices) >= 0).all(), "Indices should be non-decreasing"

    # Test eval mode with AUTO_STRIDE
    indices, stride = select_frame_indices(
        is_training=False,
        num_frames_total=100,
        num_to_select=10,
        min_stride=1,
        max_stride=0,
        test_sample_mode=TestSampleMode.AUTO_STRIDE,
    )

    assert len(indices) == 10, f"Expected 10 frames, got {len(indices)}"

    print("test_select_frame_indices PASSED!")


def test_select_frame_indices_training_can_sample_last_legal_start(monkeypatch: MonkeyPatch) -> None:
    """Training frame selection should not exclude the valid tail starts."""
    import importlib.util

    # Declared test adaptation (MR-O Q-50, RF-056-VR-GAP): the subject is located from this file, so the lookup
    # holds for any working directory and in the assembled layout; the legacy literal is repository-root relative.
    module_path = Path(__file__).resolve().parents[1] / "data_utils.py"
    spec = importlib.util.spec_from_file_location("data_utils_under_test", module_path)
    assert spec is not None
    assert spec.loader is not None
    data_utils_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data_utils_module)
    select_frame_indices = data_utils_module.select_frame_indices

    calls: list[tuple[int, int | None]] = []

    def fake_randint(low: int, high: int | None = None, size=None, dtype=int) -> int:
        del size, dtype
        calls.append((low, high))
        if len(calls) == 1:
            return 2
        assert high is not None
        return high - 1

    monkeypatch.setattr(np.random, "randint", fake_randint)

    indices, stride = select_frame_indices(
        is_training=True,
        num_frames_total=100,
        num_to_select=10,
        min_stride=1,
        max_stride=2,
    )

    assert stride == 2
    assert calls[1] == (0, 82)
    assert indices[-1] == 99
