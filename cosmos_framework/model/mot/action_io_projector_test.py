# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

import pytest
import torch

from cosmos_framework.model.common.domain_aware_linear import DomainAwareLinear
from cosmos_framework.model.mot.action_io_projector import (
    ACTION_IO_PROJECTOR_DOMAIN_AWARE,
    ACTION_IO_PROJECTOR_SHARED_WEIGHT_BIAS,
    ACTION_IO_PROJECTOR_SHARED_WEIGHT_NO_BIAS,
    SharedWeightBiasLinear,
    SharedWeightNoBiasLinear,
    build_action_io_projector,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("projector_cls", "expected"),
    [
        (SharedWeightBiasLinear, torch.tensor([[4.5, 9.5], [4.5, 9.5]])),
        (SharedWeightNoBiasLinear, torch.tensor([[4.0, 10.0], [4.0, 10.0]])),
    ],
)
def test_shared_projector_output_is_independent_of_type_id(
    projector_cls: type[torch.nn.Module], expected: torch.Tensor
) -> None:
    layer = projector_cls(input_size=2, output_size=2, num_types=3)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))  # [O,I]
        if isinstance(layer, SharedWeightBiasLinear):
            layer.bias.copy_(torch.tensor([0.5, -0.5]))  # [O]

    x = torch.tensor([[2.0, 1.0], [2.0, 1.0]])  # [B,I]
    output = layer(x, torch.tensor([-100, 1_000]))  # [B,O]
    scalar_output = layer(x, torch.tensor(99))  # [B,O]
    empty_output = layer(x, torch.empty(0, dtype=torch.long))  # [B,O]

    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(scalar_output, expected)
    torch.testing.assert_close(empty_output, expected)


@pytest.mark.parametrize("projector_cls", [SharedWeightBiasLinear, SharedWeightNoBiasLinear])
def test_shared_projector_supports_rank_three_and_rejects_other_ranks(
    projector_cls: type[torch.nn.Module],
) -> None:
    layer = projector_cls(input_size=2, output_size=2, num_types=2)
    output = layer(torch.zeros(2, 3, 2), torch.tensor([0, 1]))  # [B,T,O]
    assert output.shape == (2, 3, 2)

    with pytest.raises(ValueError, match="rank-2 or rank-3"):
        layer(torch.zeros(1, 1, 1, 2), torch.tensor([0]))  # [B,T,H,I], [B]


def test_shared_weight_projectors_have_expected_parameters() -> None:
    bias = SharedWeightBiasLinear(input_size=2, output_size=3, num_types=4)
    no_bias = SharedWeightNoBiasLinear(input_size=2, output_size=3, num_types=4)

    assert bias.weight.shape == (3, 2)
    assert bias.bias.shape == (3,)
    assert list(bias.state_dict()) == ["weight", "bias"]
    assert no_bias.weight.shape == (3, 2)
    assert list(no_bias.state_dict()) == ["weight"]
    assert not hasattr(no_bias, "bias")


def test_builder_selects_supported_projectors() -> None:
    domain_aware = build_action_io_projector(ACTION_IO_PROJECTOR_DOMAIN_AWARE, 2, 3, 4)
    shared_bias = build_action_io_projector(ACTION_IO_PROJECTOR_SHARED_WEIGHT_BIAS, 2, 3, 4)
    shared_no_bias = build_action_io_projector(ACTION_IO_PROJECTOR_SHARED_WEIGHT_NO_BIAS, 2, 3, 4)

    assert isinstance(domain_aware, DomainAwareLinear)
    assert isinstance(shared_bias, SharedWeightBiasLinear)
    assert isinstance(shared_no_bias, SharedWeightNoBiasLinear)


@pytest.mark.parametrize("projector_cls", [SharedWeightBiasLinear, SharedWeightNoBiasLinear])
def test_projector_initialization_supports_shared_projectors(projector_cls: type[torch.nn.Module]) -> None:
    layer = projector_cls(input_size=8, output_size=4, num_types=3)
    with torch.no_grad():
        layer.weight.zero_()
        if isinstance(layer, SharedWeightBiasLinear):
            layer.bias.fill_(1.0)

    layer.initialize_action_parameters(std=0.125)

    assert float(layer.weight.detach().std()) > 0.0
    if isinstance(layer, SharedWeightBiasLinear):
        torch.testing.assert_close(layer.bias, torch.zeros_like(layer.bias))


def test_builder_rejects_unknown_projector_type() -> None:
    with pytest.raises(ValueError, match="Unsupported action_io_projector_type"):
        build_action_io_projector("shared_weight_type_bias", 2, 3, 4)
