# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest
import torch
from torch.nn import functional as F

from cosmos_framework.model.mot.complementary_kv import ComplementaryKVLinear


@pytest.mark.L0
@pytest.mark.CPU
def test_restored_delta_factors_affect_projection() -> None:
    layer = ComplementaryKVLinear(4, 8, head_dim=2, rank=1, delta_lambda=0.5)
    weights = {name: torch.randn_like(value) for name, value in layer.state_dict().items()}
    assert set(weights) == {"weight", "delta_a.weight", "delta_b.weight"}
    layer.load_state_dict(weights, strict=True)
    inputs = torch.randn(3, 4)  # [N,D]
    expected = F.linear(inputs, weights["weight"]) + 0.5 * F.linear(
        F.linear(inputs, weights["delta_b.weight"]), weights["delta_a.weight"]
    )  # [N,H*d]
    torch.testing.assert_close(layer(inputs), expected)
