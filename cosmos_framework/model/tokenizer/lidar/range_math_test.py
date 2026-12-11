# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import numpy as np
import pytest

from cosmos_framework.model.tokenizer.lidar.range_math import normalize_range_map


@pytest.mark.L0
@pytest.mark.CPU
def test_normalize_range_map_clips_and_scales() -> None:
    metric = np.asarray([0.0, 5.0, 52.5, 100.0, 120.0], dtype=np.float32)
    normalized = normalize_range_map(metric)
    np.testing.assert_allclose(normalized, [-1.0, -1.0, 0.0, 1.0, 1.0])
