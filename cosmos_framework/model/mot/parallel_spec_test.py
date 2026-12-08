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

"""Exact declarative parallel metadata for the Cosmos3 VFM network."""

import inspect

import pytest
import torch

from cosmos_framework.contracts.model import ParallelSpec
from cosmos_framework.model.mot.network import Cosmos3VFMNetwork
from cosmos_framework.model.mot.parallel_spec import COSMOS3_VFM_PARALLEL_SPEC
from cosmos_framework.model.mot.unified_mot import MoTDecoderLayer, PackedAttentionMoT

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_parallel_spec_uses_actual_classes_and_exact_values() -> None:
    spec: ParallelSpec = COSMOS3_VFM_PARALLEL_SPEC

    assert spec.activation_checkpoint is not None
    assert spec.activation_checkpoint.target.module_types == (MoTDecoderLayer,)
    assert spec.activation_checkpoint.target.selector is None

    assert len(spec.compile) == 2
    decoder_compile, vfm_compile = spec.compile
    assert decoder_compile.target.module_types == (MoTDecoderLayer,)
    assert decoder_compile.methods == ()
    assert decoder_compile.fullgraph is True
    assert decoder_compile.dynamic == "compile_dynamic"
    assert vfm_compile.target.module_types == (Cosmos3VFMNetwork,)
    assert vfm_compile.methods == (
        "_encode_text",
        "_encode_vision",
        "_encode_action",
        "_decode_vision",
        "_decode_action",
    )
    assert vfm_compile.fullgraph is True
    assert vfm_compile.dynamic is True

    assert spec.fsdp is not None
    assert spec.fsdp.decoder_target.module_types == (MoTDecoderLayer,)
    assert spec.fsdp.root_target.module_types == (Cosmos3VFMNetwork,)
    assert spec.fsdp.decoder_forward_methods == ("reasoner_forward",)
    assert spec.fsdp.root_forward_methods == ()
    assert spec.fsdp.share_mixed_precision_policy is True

    assert spec.context_parallel is not None
    assert spec.context_parallel.attention_target.module_types == (PackedAttentionMoT,)
    sequence_sharded, replicated = spec.context_parallel.layouts
    assert (
        sequence_sharded.attention_io_layout,
        sequence_sharded.attention_implementations,
        sequence_sharded.local_head_output_projection,
    ) == ("sequence_sharded", ("two_way", "three_way"), False)
    assert (
        replicated.attention_io_layout,
        replicated.attention_implementations,
        replicated.local_head_output_projection,
    ) == ("replicated", None, True)
    assert spec.context_parallel.sequence_execution_target.module_types == (Cosmos3VFMNetwork,)
    assert spec.context_parallel.sequence_execution_attribute == "sequence_execution"
    assert spec.tensor_parallel is None


def test_parallel_spec_preserves_all_five_adjacent_pass_edges() -> None:
    assert tuple((edge.before, edge.after) for edge in COSMOS3_VFM_PARALLEL_SPEC.ordering_constraints) == (
        ("decoder_context_parallel", "decoder_activation_checkpoint"),
        ("decoder_activation_checkpoint", "decoder_compile"),
        ("decoder_compile", "decoder_fsdp"),
        ("decoder_fsdp", "vfm_method_compile"),
        ("vfm_method_compile", "root_fsdp"),
    )


def test_parallel_spec_is_declarative_and_owns_no_module_state() -> None:
    source = inspect.getsource(__import__("cosmos_framework.model.mot.parallel_spec", fromlist=["*"]))
    forbidden_calls = ("torch.compile(", "fully_shard(", "init_process_group(", "all_to_all(", "all_reduce(")

    assert not any(call in source for call in forbidden_calls)
    assert not isinstance(COSMOS3_VFM_PARALLEL_SPEC, torch.nn.Module)
    assert not any(isinstance(value, torch.nn.Module) for value in vars(COSMOS3_VFM_PARALLEL_SPEC).values())
