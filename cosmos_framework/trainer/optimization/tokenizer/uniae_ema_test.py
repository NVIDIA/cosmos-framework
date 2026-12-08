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

"""Tests for tokenizer-specific EMA behavior."""

from __future__ import annotations

import pytest
import torch

from cosmos_framework.trainer.optimization.ema import TokenizerEMAModelTracker
from cosmos_framework.trainer.pipelines.base import PipelineBase


@pytest.mark.L0
def test_parameter_filter_remains_stable_across_requires_grad_changes() -> None:
    """Phase-specific EMA membership must remain fixed after initialization."""
    model = PipelineBase()
    model.decoder = torch.nn.Linear(2, 2, bias=False)
    model.discriminator = torch.nn.Linear(2, 1, bias=False)
    tracker = TokenizerEMAModelTracker(
        model,
        beta=0.5,
        parameter_filter=lambda name, _parameter: name.startswith("decoder."),
    )
    original_decoder = model.decoder.weight.detach().clone()  # [2,2]
    original_discriminator = model.discriminator.weight.detach().clone()  # [1,2]

    model.decoder.weight.requires_grad_(False)
    model.discriminator.weight.requires_grad_(False)
    with torch.no_grad():
        model.decoder.weight.add_(2.0)  # [2,2]
        model.discriminator.weight.add_(3.0)  # [1,2]
    tracker.update_average(model)

    assert set(tracker.state_dict()) == {"decoder-weight"}
    torch.testing.assert_close(tracker.state_dict()["decoder-weight"], original_decoder + 1.0)
    tracker.copy_to(model)
    torch.testing.assert_close(model.decoder.weight, original_decoder + 1.0)
    torch.testing.assert_close(model.discriminator.weight, original_discriminator + 3.0)


@pytest.mark.L0
def test_copy_to_membership_failure_does_not_partially_mutate_model() -> None:
    """Membership validation must finish before the first EMA parameter copy."""
    model = PipelineBase()
    model.net = torch.nn.Linear(2, 2, bias=True)
    tracker = TokenizerEMAModelTracker(model, beta=0.5)

    regular_weight = model.net.weight.detach().clone()  # [2,2]
    replacement_bias = torch.nn.Parameter(model.net.bias.detach().clone() + 3.0)  # [2]
    tracker._buffers["net-weight"].add_(10.0)  # [2,2]
    model.net.bias = replacement_bias
    regular_bias = replacement_bias.detach().clone()  # [2]

    with pytest.raises(RuntimeError, match="found 1 of 2"):
        tracker.copy_to(model)

    torch.testing.assert_close(model.net.weight, regular_weight)
    torch.testing.assert_close(model.net.bias, regular_bias)
