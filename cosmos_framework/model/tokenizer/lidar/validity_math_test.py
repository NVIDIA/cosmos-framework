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

import pytest
import torch

from cosmos_framework.model.tokenizer.lidar.validity_math import (
    DEFAULT_VALIDITY_THRESHOLD,
    validate_validity_threshold,
    validity_mask,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("threshold", [0.0, 1.0, -0.1, 1.5])
def test_validity_threshold_rejects_degenerate_cuts(threshold: float) -> None:
    """Zero keeps every ray and one drops every ray, so both erase the prediction."""
    with pytest.raises(ValueError, match="validity_threshold"):
        validate_validity_threshold(threshold)


def test_validity_threshold_accepts_the_sweep_points_and_normalizes_type() -> None:
    """The cut is read from config, so it arrives as whatever OmegaConf held."""
    assert validate_validity_threshold(DEFAULT_VALIDITY_THRESHOLD) == 0.5
    assert validate_validity_threshold(0.7) == pytest.approx(0.7)
    assert validate_validity_threshold(0.99) == pytest.approx(0.99)
    assert isinstance(validate_validity_threshold("0.7"), float)  # type: ignore[arg-type]


def test_validity_mask_reads_a_resolved_channel_without_sigmoid() -> None:
    assert validity_mask(torch.tensor([1.0, 0.0, 0.56, 0.44])).tolist() == [True, False, True, False]
