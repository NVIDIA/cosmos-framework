# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.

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
