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

"""The reasoner RMSNorms' opt-in fp32-affine mode; the default keeps each model's own rounding."""

import pytest
import torch

from cosmos_framework.model.reasoner.qwen3_vl.qwen3_vl import Qwen3VLTextRMSNorm
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import Qwen3VLMoeTextRMSNorm


def _normalized(hidden_states: torch.Tensor, epsilon: float) -> torch.Tensor:  # [N,D] -> fp32 [N,D]
    hidden_fp32 = hidden_states.float()  # [N,D]
    return hidden_fp32 * torch.rsqrt(hidden_fp32.pow(2).mean(-1, keepdim=True) + epsilon)  # [N,D]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("norm_type", [Qwen3VLTextRMSNorm, Qwen3VLMoeTextRMSNorm])
def test_qwen_rms_norm_fp32_affine_is_opt_in_and_rounds_once(norm_type: type[torch.nn.Module]) -> None:
    norm = norm_type(4).to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([1.25, -0.75, 0.5, 2.0]))
    hidden = torch.tensor([[2.0, -3.0, 4.0, 1.0], [0.1, 0.7, -1.3, 2.9]], dtype=torch.bfloat16)  # [N,D]
    hidden.requires_grad_(True)
    reference = hidden.detach().clone().requires_grad_(True)  # [N,D]
    weight = norm.weight.detach().clone().requires_grad_(True)  # [D]

    assert not norm.fp32_affine
    with torch.no_grad():
        native = (weight * _normalized(reference, norm.variance_epsilon).to(torch.bfloat16)).detach()  # [N,D]
        torch.testing.assert_close(norm(hidden), native, rtol=0, atol=0)

    norm.fp32_affine = True
    actual = norm(hidden)  # [N,D]
    expected = (weight.float() * _normalized(reference, norm.variance_epsilon)).to(torch.bfloat16)  # [N,D]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = torch.tensor([[0.5, -1.0, 1.5, 0.25], [1.0, 2.0, -0.5, 0.75]], dtype=torch.bfloat16)  # [N,D]
    actual.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(hidden.grad, reference.grad, rtol=0, atol=0)
    torch.testing.assert_close(norm.weight.grad, weight.grad, rtol=0, atol=0)
    # The mode is per instance and outside the checkpoint.
    assert tuple(norm.state_dict()) == ("weight",)
    assert not norm_type(4).fp32_affine
