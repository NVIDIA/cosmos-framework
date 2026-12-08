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

import numpy as np
import pytest

from cosmos_framework.data.tokenizer.lidar.range_projection import LidarRangeProjectionConfig
from cosmos_framework.model.tokenizer.lidar.geometry import pandar128_ray_directions, range_map_to_xyz


@pytest.mark.L0
@pytest.mark.CPU
def test_range_map_to_xyz_uses_calibrated_pandar_geometry() -> None:
    metric_range = np.zeros((128, 4), dtype=np.float32)
    valid = np.zeros_like(metric_range, dtype=bool)
    metric_range[41] = np.asarray([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    valid[41, :3] = True

    xyz, indices = range_map_to_xyz(metric_range, valid)

    expected = np.asarray(
        [
            [-10.0, 0.0, 0.0],
            [0.0, 20.0, 0.0],
            [30.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(xyz, expected, atol=1e-5, rtol=0.0)
    np.testing.assert_array_equal(indices, np.asarray([41 * 4, 41 * 4 + 1, 41 * 4 + 2]))


@pytest.mark.L0
@pytest.mark.CPU
def test_range_map_to_xyz_requires_pandar_height() -> None:
    metric_range = np.ones((64, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="Pandar128 elevations"):
        range_map_to_xyz(metric_range, np.ones_like(metric_range, dtype=bool))


@pytest.mark.L0
@pytest.mark.CPU
def test_range_map_to_xyz_preserves_1800_bin_azimuths() -> None:
    metric_range = np.zeros((128, 1800), dtype=np.float32)
    valid = np.zeros_like(metric_range, dtype=bool)
    columns = np.asarray([0, 450, 900, 1350])
    metric_range[41, columns] = 10.0
    valid[41, columns] = True

    xyz, _ = range_map_to_xyz(metric_range, valid)

    np.testing.assert_allclose(
        xyz,
        np.asarray(
            [
                [-10.0, 0.0, 0.0],
                [0.0, 10.0, 0.0],
                [10.0, 0.0, 0.0],
                [0.0, -10.0, 0.0],
            ],
            dtype=np.float32,
        ),
        atol=1e-5,
        rtol=0.0,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_ray_directions_agree_with_sparse_unprojection() -> None:
    """The dense loss-side rays and the sparse eval-side unprojection must agree.

    The point loss scales these directions by metric range, while LiDARBench
    scores the clouds ``range_map_to_xyz`` builds. If the two ever disagreed on
    an axis or a sign, training would be optimizing a differently oriented
    scene than evaluation measures, and nothing else would notice.
    """
    projection = LidarRangeProjectionConfig(semantic_width=1800, model_width=1800)
    metric_range = np.zeros((128, 1800), dtype=np.float32)
    valid = np.zeros_like(metric_range, dtype=bool)
    for row, column in ((41, 0), (41, 450), (7, 900), (120, 1350)):
        metric_range[row, column] = 10.0 + row
        valid[row, column] = True

    xyz, indices = range_map_to_xyz(metric_range, valid, range_projection=projection)
    dense = pandar128_ray_directions(range_projection=projection) * metric_range[..., None]  # [H,W,3]

    assert xyz.shape == (4, 3)
    np.testing.assert_allclose(xyz, dense.reshape(-1, 3)[indices], atol=1e-4, rtol=0.0)


@pytest.mark.L0
@pytest.mark.CPU
def test_ray_directions_require_pandar_height() -> None:
    projection = LidarRangeProjectionConfig(native_height=64, semantic_height=64)

    with pytest.raises(ValueError, match="Pandar128 elevations"):
        pandar128_ray_directions(range_projection=projection)
