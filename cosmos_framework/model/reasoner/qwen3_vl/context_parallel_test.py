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

"""The Qwen3-VL context-parallel binding, with the objective its caller declares."""

from types import SimpleNamespace

import pytest
from torch import nn

from cosmos_framework.model.reasoner.qwen3_vl.context_parallel import qwen3_vl_context_parallel_spec

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Linear(2, 2)


def _net(layers: int = 2) -> nn.Module:
    net = nn.Module()
    net.model = nn.Module()
    net.model.language_model = nn.Module()
    net.model.language_model.layers = nn.ModuleList([_Layer() for _ in range(layers)])
    net.config = SimpleNamespace(text_config=SimpleNamespace(num_attention_heads=4))
    return net


@pytest.mark.parametrize(
    ("fused_ce_enabled", "external_objective", "keep_full_inputs"),
    [(True, False, False), (False, True, False), (True, False, True)],
)
def test_the_spec_binds_the_native_decoder_with_the_declared_objective(
    fused_ce_enabled: bool, external_objective: bool, keep_full_inputs: bool
) -> None:
    net = _net()
    spec = qwen3_vl_context_parallel_spec(
        net,
        fused_ce_enabled=fused_ce_enabled,
        external_objective=external_objective,
        keep_full_inputs=keep_full_inputs,
    )

    decoder = net.model.language_model
    assert spec.decoder is decoder
    assert spec.attention_modules == tuple(layer.self_attn for layer in decoder.layers)
    assert spec.text_config is net.config.text_config
    assert (spec.fused_ce_enabled, spec.external_objective) == (fused_ce_enabled, external_objective)
    assert spec.position_axes == 3 and spec.require_default_rope
    # A backbone that fuses vision does so before the slice; full inputs reach the decoder unfused.
    assert spec.keep_full_inputs is keep_full_inputs
    assert spec.fusion_module is (None if keep_full_inputs else net.model)
    assert not spec.requires_packed and spec.decoder_packing_key is None


def test_a_model_without_native_decoder_layers_is_refused() -> None:
    net = _net()
    del net.model.language_model

    with pytest.raises(TypeError, match="exposes no model.language_model.layers"):
        qwen3_vl_context_parallel_spec(net, external_objective=True)
