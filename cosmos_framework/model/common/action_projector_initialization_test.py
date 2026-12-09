# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

import pytest
import torch

from cosmos_framework.model.common.domain_aware_linear import DomainAwareLinear

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_projector_initialization_supports_domain_aware_projector() -> None:
    layer = DomainAwareLinear(input_size=8, output_size=4, num_domains=3)
    with torch.no_grad():
        layer.fc.weight.zero_()
        layer.bias.weight.fill_(1.0)

    layer.initialize_action_parameters(std=0.125)

    assert float(layer.fc.weight.detach().std()) > 0.0
    torch.testing.assert_close(layer.bias.weight, torch.zeros_like(layer.bias.weight))
