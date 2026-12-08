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

from cosmos_framework.evaluation.tokenizer.radar.stats import (
    error_distribution,
    ratio,
    within,
    wrap_signed,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_error_distribution() -> None:
    summary = error_distribution([-1.0, 1.0, 2.0, -4.0])
    assert summary["count"] == 4
    assert summary["bias"] == -0.5
    assert summary["mae"] == 2.0
    assert summary["rmse"] == pytest.approx(np.sqrt(22 / 4))
    assert summary["median"] == 0.0
    assert summary["p50_abs"] == 1.5
    assert summary["max_abs"] == 4.0
    assert error_distribution([])["mae"] is None and error_distribution([])["count"] == 0
    with pytest.raises(ValueError):
        error_distribution([np.inf])


@pytest.mark.L0
@pytest.mark.CPU
def test_wrap_tolerance_and_ratio() -> None:
    np.testing.assert_allclose(wrap_signed([359.0, -181.0, 180.0], 360.0), [-1.0, 179.0, -180.0])
    np.testing.assert_allclose(wrap_signed([19.9], [20.0]), [-0.1], atol=1e-12)
    assert within(0.1 + 0.2, 0.3) and not within(0.31, 0.3)
    assert ratio(1, 0) is None and ratio(1, 4) == 0.25
