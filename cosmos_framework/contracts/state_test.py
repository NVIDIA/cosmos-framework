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
from typing import Any, get_args, get_type_hints

import pytest
import torch

from cosmos_framework.contracts.state import (
    KVToStore,
    MemoryStatePort,
    MemoryValuePort,
    ReasonerKVCachePort,
    TextLayerCachePort,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_memory_value_capability_is_a_read_only_property() -> None:
    capability = MemoryValuePort.__dict__["supports_context_parallel_attention"]
    assert isinstance(capability, property)
    assert capability.fset is None
    assert capability.fget is not None
    assert get_type_hints(capability.fget) == {"return": bool}


@pytest.mark.L0
@pytest.mark.CPU
def test_memory_value_names_the_text_cache_context_parallel_attention_reuses() -> None:
    """At main T context-parallel attention reads and writes three fields of the request-owned caption cache."""
    text_cache = MemoryValuePort.__dict__["text_cache"]
    assert isinstance(text_cache, property)
    assert text_cache.fset is None
    assert text_cache.fget is not None
    assert get_type_hints(text_cache.fget) == {"return": TextLayerCachePort | None}
    assert get_type_hints(TextLayerCachePort) == {
        "exchanged": tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        "exchanged_normalized_k": torch.Tensor | None,
        "scattered_output": torch.Tensor | None,
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_memory_state_signatures_preserve_the_existing_payloads() -> None:
    assert get_args(KVToStore) == (torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor)
    assert get_type_hints(MemoryStatePort.init) == {
        "hidden_states": dict[Any, Any],
        "device": torch.device,
        "return": type(None),
    }
    assert get_type_hints(MemoryStatePort.read_for_layer) == {
        "layer_idx": int,
        "return": MemoryValuePort,
    }
    assert get_type_hints(MemoryStatePort.write_for_layer) == {
        "layer_idx": int,
        "kv_to_store": KVToStore,
        "return": type(None),
    }
    assert get_type_hints(MemoryStatePort.is_gen_only) == {"return": bool}
    assert get_type_hints(MemoryStatePort.requires_natten_metadata) == {"return": bool}


@pytest.mark.L0
@pytest.mark.CPU
def test_memory_state_parameter_names_and_defaults_match_anchors() -> None:
    expected_parameters = {
        "init": ["self", "hidden_states", "device"],
        "read_for_layer": ["self", "layer_idx"],
        "write_for_layer": ["self", "layer_idx", "kv_to_store"],
        "is_gen_only": ["self"],
        "requires_natten_metadata": ["self"],
    }
    for method_name, names in expected_parameters.items():
        signature = inspect.signature(getattr(MemoryStatePort, method_name))
        assert list(signature.parameters) == names
        assert all(parameter.default is inspect.Parameter.empty for parameter in signature.parameters.values())


@pytest.mark.L0
@pytest.mark.CPU
def test_reasoner_kv_cache_port_is_the_exact_read_update_view() -> None:
    seq_len = ReasonerKVCachePort.__dict__["seq_len"]
    assert isinstance(seq_len, property)
    assert seq_len.fset is None
    assert seq_len.fget is not None
    assert get_type_hints(seq_len.fget) == {"return": int}
    assert get_type_hints(ReasonerKVCachePort.update) == {
        "layer_idx": int,
        "k": torch.Tensor,
        "v": torch.Tensor,
        "return": tuple[torch.Tensor, torch.Tensor],
    }
    assert list(inspect.signature(ReasonerKVCachePort.update).parameters) == ["self", "layer_idx", "k", "v"]
    public_names = {name for name in ReasonerKVCachePort.__dict__ if not name.startswith("_")}
    assert public_names == {"seq_len", "update"}
