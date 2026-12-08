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

from cosmos_framework.model.tokenizer.lidar.range_math import normalize_range_map


@pytest.mark.L0
@pytest.mark.CPU
def test_normalize_range_map_clips_and_scales() -> None:
    metric = np.asarray([0.0, 5.0, 52.5, 100.0, 120.0], dtype=np.float32)
    normalized = normalize_range_map(metric)
    np.testing.assert_allclose(normalized, [-1.0, -1.0, 0.0, 1.0, 1.0])
