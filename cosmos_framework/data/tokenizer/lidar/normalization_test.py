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

from cosmos_framework.data.tokenizer.lidar.preprocessing import (
    network_range_to_metric,
    unnormalize_range_map,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_prediction_overshoot_is_clamped_for_output_but_masked_for_display() -> None:
    """The two inverse-range callers disagree on overshoot, and that is deliberate.

    A decoded public sweep clamps back to the range envelope, while the display
    helper leaves the value alone and lets the derived mask drop it, so neither
    path silently adopts the other's handling.
    """
    overshoot = torch.tensor([[[1.5]]])

    torch.testing.assert_close(
        network_range_to_metric(overshoot, min_range=5.0, max_range=100.0),
        torch.tensor([[[100.0]]]),
    )
    unclamped, mask = unnormalize_range_map(overshoot, min_range=5.0, max_range=100.0)
    torch.testing.assert_close(unclamped, torch.tensor([[[0.0]]]))
    assert not bool(mask.any())
