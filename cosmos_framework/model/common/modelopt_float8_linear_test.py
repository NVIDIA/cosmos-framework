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
from torch import nn

from cosmos_framework.model.common.modelopt_float8_linear import _ModelOptFloat8Linear


def _initialized_linear() -> _ModelOptFloat8Linear:
    linear = _ModelOptFloat8Linear(2, 3, bias=True, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1.0, 2.0], [-1.0, 0.5], [0.0, -2.0]]))  # [3,2]
        assert linear.bias is not None
        linear.bias.copy_(torch.tensor([0.25, -0.5, 1.0]))  # [3]
    return linear


@pytest.mark.L0
@pytest.mark.CPU
def test_modelopt_float8_linear_preserves_nn_linear_state_and_construction_rng() -> None:
    torch.manual_seed(2704)
    expected = nn.Linear(2, 3, bias=True, dtype=torch.float32)
    expected_rng = torch.get_rng_state().clone()  # [R]
    torch.manual_seed(2704)
    actual = _ModelOptFloat8Linear(2, 3, bias=True, dtype=torch.float32)
    actual_rng = torch.get_rng_state().clone()  # [R]

    assert list(actual.state_dict()) == ["weight", "bias"]
    torch.testing.assert_close(actual.weight, expected.weight, rtol=0.0, atol=0.0)
    assert actual.bias is not None
    assert expected.bias is not None
    torch.testing.assert_close(actual.bias, expected.bias, rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual_rng, expected_rng, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("input_shape", [(2, 2), (1, 2, 2)])
@pytest.mark.L0
@pytest.mark.CPU
def test_modelopt_float8_linear_ordinary_forward_and_backward(input_shape: tuple[int, ...]) -> None:
    linear = _initialized_linear()
    inputs = torch.tensor([[1.0, 2.0], [-3.0, 4.0]]).reshape(input_shape).requires_grad_()  # [...,2]
    output = linear(inputs)  # [...,3]
    expected = torch.tensor([[5.25, -0.5, -3.0], [5.25, 4.5, -7.0]]).reshape(*input_shape[:-1], 3)  # [...,3]

    torch.testing.assert_close(output, expected, rtol=0.0, atol=0.0)
    assert output.dtype == torch.float32
    output.sum().backward()
    assert inputs.grad is not None
    assert linear.weight.grad is not None
    assert linear.bias is not None
    assert linear.bias.grad is not None
    expected_input_gradient = torch.tensor([[0.0, 0.5], [0.0, 0.5]]).reshape(input_shape)  # [...,2]
    expected_weight_gradient = torch.tensor([[-2.0, 6.0], [-2.0, 6.0], [-2.0, 6.0]])  # [3,2]
    expected_bias_gradient = torch.tensor([2.0, 2.0, 2.0])  # [3]
    torch.testing.assert_close(inputs.grad, expected_input_gradient, rtol=0.0, atol=0.0)
    torch.testing.assert_close(linear.weight.grad, expected_weight_gradient, rtol=0.0, atol=0.0)
    torch.testing.assert_close(linear.bias.grad, expected_bias_gradient, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(("input_shape", "output_shape"), [((0, 2), (0, 3)), ((2, 0, 2), (2, 0, 3))])
@pytest.mark.L0
@pytest.mark.CPU
def test_modelopt_float8_linear_empty_inputs_preserve_leading_shape(
    input_shape: tuple[int, ...], output_shape: tuple[int, ...]
) -> None:
    linear = _initialized_linear()
    inputs = torch.empty(input_shape, dtype=torch.float32, requires_grad=True)  # [...,2]
    output = linear(inputs)  # [...,3]

    assert output.shape == output_shape
    assert output.dtype == inputs.dtype
