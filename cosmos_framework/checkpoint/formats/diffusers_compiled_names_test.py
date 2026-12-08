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

"""RF-033-1: the Diffusers loader addresses a compiled network's tensors by their canonical names.

``torch.compile`` registers an ``OptimizedModule`` per decoder block, whose children live under ``_orig_mod``; the
loader reads the model through torch's DCP state-dict API, as the original ``get_model_state_dict`` + ``dcp.load``
path did (``inference/model.py:653-662``), so compiled and uncompiled networks present the same names."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from cosmos_framework.checkpoint.formats.diffusers import _canonical_state_dict

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.Linear(2, 2)
        self.register_buffer("rope", torch.ones(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.self_attn(x)


class _Network(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Block(), _Block()])
        self.head = nn.Linear(2, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.layers[1](self.layers[0](x)))


def _compile_blocks(network: _Network) -> _Network:
    # model/mot/parallelize.py apply_compile: per-block torch.compile, re-registered under the same name.
    for layer_id, block in network.layers.named_children():
        network.layers.register_module(layer_id, torch.compile(block, fullgraph=True))
    return network


def test_uncompiled_network_is_read_unchanged() -> None:
    network = _Network().requires_grad_(False)
    plain = network.state_dict()
    canonical = _canonical_state_dict(network)
    # Same names, same order, same storage: the eager route is untouched.
    assert list(canonical) == list(plain)
    assert all(canonical[name].data_ptr() == plain[name].data_ptr() for name in plain)
    assert all(canonical[name].shape == plain[name].shape for name in plain)


def test_compiled_network_presents_the_uncompiled_names_over_the_same_storage() -> None:
    network = _Network().requires_grad_(False)
    expected = set(network.state_dict())
    _compile_blocks(network)
    assert all(isinstance(block, torch._dynamo.eval_frame.OptimizedModule) for block in network.layers)
    assert {name for name in network.state_dict() if "_orig_mod" in name}  # what the raw state_dict shows
    canonical = _canonical_state_dict(network)
    assert set(canonical) == expected
    weight = network.layers[0]._orig_mod.self_attn.weight
    assert canonical["layers.0.self_attn.weight"].data_ptr() == weight.data_ptr()
    with torch.no_grad():
        canonical["layers.0.self_attn.weight"].copy_(torch.full((2, 2), 7.0))
    assert bool((weight == 7).all())
    # The loader's module lookups by plain name resolve through OptimizedModule's attribute forwarding.
    assert isinstance(network.get_submodule("layers.0.self_attn"), nn.Linear)


def test_meta_network_is_read_before_materialization() -> None:
    # _checkpoint_plan validates the plan on the meta network (inference/loading/mot.py), compiled or not.
    with torch.device("meta"):
        network = _Network()
    expected = set(network.state_dict())
    _compile_blocks(network)
    canonical = _canonical_state_dict(network)
    assert set(canonical) == expected
    assert all(value.is_meta for value in canonical.values())
