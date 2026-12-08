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

import inspect

import pytest

from cosmos_framework.model.mot.nemotron import Nemotron3DenseVLTextForCausalLM
from cosmos_framework.model.mot.qwen3_vl import Qwen3VLTextForCausalLM
from cosmos_framework.model.mot.qwen3_vl_moe import Qwen3VLMoeTextForCausalLM


@pytest.mark.L0
@pytest.mark.CPU
def test_sample_lbl_controls_are_moe_init_configuration() -> None:
    """Sample-LBL controls belong to MoE initialization, never model forward or dense APIs."""
    lbl_config_parameter = "lbl_config"
    legacy_sample_lbl_parameters = {
        "sample_load_balancing_stats_config",
        "compute_sample_load_balancing_und",
        "compute_sample_load_balancing_gen",
    }
    moe_init_parameters = inspect.signature(Qwen3VLMoeTextForCausalLM.__init__).parameters
    assert lbl_config_parameter in moe_init_parameters
    assert legacy_sample_lbl_parameters.isdisjoint(moe_init_parameters)

    wrappers = [
        Qwen3VLTextForCausalLM,
        Qwen3VLMoeTextForCausalLM,
        Nemotron3DenseVLTextForCausalLM,
    ]
    for wrapper in wrappers:
        forward_parameters = inspect.signature(wrapper.forward).parameters
        assert lbl_config_parameter not in forward_parameters
        assert legacy_sample_lbl_parameters.isdisjoint(forward_parameters)

    dense_wrappers = [Qwen3VLTextForCausalLM, Nemotron3DenseVLTextForCausalLM]
    for wrapper in dense_wrappers:
        init_parameters = inspect.signature(wrapper.__init__).parameters
        assert lbl_config_parameter not in init_parameters
        assert legacy_sample_lbl_parameters.isdisjoint(init_parameters)
