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

from typing import Any

import pytest
import torch

from cosmos_framework.inference.optimization.interactive.frustum_retrieval import (
    FrustumHistorySelector,
)
from cosmos_framework.model.mot.causal.kv_cache import GenKVCache

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _geometry(frames: int) -> dict[str, Any]:
    return {
        "c2w": torch.eye(4).repeat(frames, 1, 1).tolist(),
        "intrinsics": [[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]],
        "image_size": [100, 80],
        "near": 1.0,
        "far": 4.0,
        "fps": 24.0,
    }


def test_selected_history_preserves_entries_and_variable_token_counts() -> None:
    cache = GenKVCache()
    entries: list[torch.Tensor] = []
    for frame in range(10):
        key = torch.full((1, frame + 1, 1, 1), float(frame))
        entries.append(key)
        cache.store_kv(key, key + 100, frame)
    cache.select_history(10, [0, 3, 9])
    key, value = cache.fetch_kv(10)
    expected = torch.cat([entries[index] for index in (0, 3, 9)], dim=1)
    torch.testing.assert_close(key, expected)
    torch.testing.assert_close(value, expected + 100)
    # Non-selected entries remain available for a later revisit.
    cache.select_history(11, [1, 2, 4])
    key, _ = cache.fetch_kv(11)
    torch.testing.assert_close(key, torch.cat([entries[index] for index in (1, 2, 4)], dim=1))
    with pytest.raises(ValueError, match="Stale"):
        cache.fetch_kv(12)
    cache.reset()
    assert cache._history_frame_indices(2) == [0, 1]


@pytest.mark.parametrize("indices", [[0, 0], [2, 1], [-1], [3], [4]])
def test_selected_history_rejects_duplicate_unordered_or_nonpast_ids(indices: list[int]) -> None:
    with pytest.raises(ValueError):
        GenKVCache().select_history(3, indices)


def test_selected_history_requires_archive_and_supports_empty_context() -> None:
    with pytest.raises(ValueError, match="unbounded"):
        GenKVCache(cache_size=64, attention_sink_size=8).select_history(70, [0, 50])
    cache = GenKVCache()
    cache.select_history(1, [])
    assert cache.fetch_kv(1) == (None, None)


def test_rgb_geometry_selects_latent_endpoints_and_checks_alignment() -> None:
    geometry = _geometry(9)
    geometry["c2w"][4][0][3] = 100.0
    selector = FrustumHistorySelector.from_rgb_geometry(geometry, 3, 4, 24.0)
    torch.testing.assert_close(selector.overlap_scores([2], [0, 1]), torch.tensor([1.0, 0.0], dtype=torch.float64))
    with pytest.raises(ValueError, match="FPS"):
        FrustumHistorySelector.from_rgb_geometry(geometry, 3, 4, 30.0)
    with pytest.raises(ValueError, match="shorter"):
        FrustumHistorySelector.from_rgb_geometry(geometry, 4, 4, 24.0)
    del geometry["intrinsics"]
    with pytest.raises(ValueError, match="missing"):
        FrustumHistorySelector.from_rgb_geometry(geometry, 3, 4, 24.0)


def test_estimated_fov_and_history_counts_are_configurable() -> None:
    geometry = _geometry(77)
    del geometry["intrinsics"]
    geometry.update(
        horizontal_fov_degrees=90.0,
        image_size=[640, 360],
        near=0.1,
        far=10.0,
        sink_size=2,
        retrieved_size=3,
        recent_size=4,
    )
    selector = FrustumHistorySelector.from_rgb_geometry(geometry, 20, 4, 24.0)
    expected_k = torch.tensor([[320.0, 0.0, 320.0], [0.0, 320.0, 180.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    torch.testing.assert_close(selector._intrinsics[0], expected_k)
    assert (selector._near, selector._far) == (0.1, 10.0)
    assert selector.select(19) == [0, 1, 12, 13, 14, 15, 16, 17, 18]
    # Setting retrieved_size=0 is a sink+recent ablation with the same geometry.
    geometry["retrieved_size"] = 0
    selector = FrustumHistorySelector.from_rgb_geometry(geometry, 20, 4, 24.0)
    assert selector.select(19) == [0, 1, 15, 16, 17, 18]


@pytest.mark.parametrize("fov", [0, 180, -1, float("inf"), float("nan"), "90", True])
def test_estimated_fov_rejects_invalid_values(fov: Any) -> None:
    geometry = _geometry(9)
    del geometry["intrinsics"]
    geometry["horizontal_fov_degrees"] = fov
    with pytest.raises(ValueError, match="horizontal_fov_degrees"):
        FrustumHistorySelector.from_rgb_geometry(geometry, 3, 4, 24.0)


def test_fov_and_intrinsics_are_mutually_exclusive() -> None:
    geometry = _geometry(9)
    geometry["horizontal_fov_degrees"] = 90
    with pytest.raises(ValueError, match="not both"):
        FrustumHistorySelector.from_rgb_geometry(geometry, 3, 4, 24.0)


@pytest.mark.parametrize("field", ["sink_size", "retrieved_size", "recent_size"])
@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_history_count_configuration_is_validated(field: str, value: int | float | bool) -> None:
    geometry = _geometry(9)
    geometry[field] = value
    with pytest.raises(ValueError, match="nonnegative integers"):
        FrustumHistorySelector.from_rgb_geometry(geometry, 3, 4, 24.0)


# test_frustum_mode_rejects_unsupported_runtime_before_loading_data and
# test_frustum_chunk2_shares_selection_across_cfg_and_clean_refresh drive the frustum branch of
# OmniMoTCausalModel.iter_samples_from_batch_autoregressive, which the standalone AR route refuses (RF-032-4 adaptation
# A4, plan D-T4-7); they are held with that branch (task_records/RF-056-SYNC2-AATCODE-deferrals.tsv).
