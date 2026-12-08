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

"""Model-authored declarative parallelism metadata for the Cosmos3 VFM."""

from dataclasses import dataclass
from typing import Callable, Literal

import torch

from cosmos_framework.contracts.model import ParallelStage
from cosmos_framework.model.mot.network import Cosmos3VFMNetwork
from cosmos_framework.model.mot.unified_mot import MoTDecoderLayer, PackedAttentionMoT


@dataclass(frozen=True)
class ModuleTarget:
    module_types: tuple[type[torch.nn.Module], ...]
    selector: Callable[[torch.nn.Module], bool] | None = None


@dataclass(frozen=True)
class ActivationCheckpoint:
    target: ModuleTarget


@dataclass(frozen=True)
class CompileTarget:
    target: ModuleTarget
    methods: tuple[str, ...]
    fullgraph: bool
    dynamic: bool | Literal["compile_dynamic"]


@dataclass(frozen=True)
class FSDP:
    decoder_target: ModuleTarget
    root_target: ModuleTarget
    decoder_forward_methods: tuple[str, ...]
    root_forward_methods: tuple[str, ...]
    share_mixed_precision_policy: bool


@dataclass(frozen=True)
class ContextParallelLayout:
    attention_io_layout: Literal["sequence_sharded", "replicated"]
    attention_implementations: tuple[str, ...] | None
    local_head_output_projection: bool


@dataclass(frozen=True)
class ContextParallel:
    attention_target: ModuleTarget
    layouts: tuple[ContextParallelLayout, ...]
    sequence_execution_target: ModuleTarget
    sequence_execution_attribute: str


@dataclass(frozen=True)
class Order:
    before: ParallelStage
    after: ParallelStage


@dataclass(frozen=True)
class Cosmos3VFMParallelSpec:
    activation_checkpoint: ActivationCheckpoint | None
    compile: tuple[CompileTarget, ...]
    fsdp: FSDP | None
    context_parallel: ContextParallel | None
    tensor_parallel: None
    ordering_constraints: tuple[Order, ...]


_DECODER_TARGET = ModuleTarget(module_types=(MoTDecoderLayer,))
_ATTENTION_TARGET = ModuleTarget(module_types=(PackedAttentionMoT,))
_ROOT_TARGET = ModuleTarget(module_types=(Cosmos3VFMNetwork,))

COSMOS3_VFM_PARALLEL_SPEC = Cosmos3VFMParallelSpec(
    activation_checkpoint=ActivationCheckpoint(target=_DECODER_TARGET),
    compile=(
        CompileTarget(
            target=_DECODER_TARGET,
            methods=(),
            fullgraph=True,
            dynamic="compile_dynamic",
        ),
        CompileTarget(
            target=_ROOT_TARGET,
            methods=("_encode_text", "_encode_vision", "_encode_action", "_decode_vision", "_decode_action"),
            fullgraph=True,
            dynamic=True,
        ),
    ),
    fsdp=FSDP(
        decoder_target=_DECODER_TARGET,
        root_target=_ROOT_TARGET,
        decoder_forward_methods=("reasoner_forward",),
        root_forward_methods=(),
        share_mixed_precision_policy=True,
    ),
    context_parallel=ContextParallel(
        attention_target=_ATTENTION_TARGET,
        layouts=(
            ContextParallelLayout(
                attention_io_layout="sequence_sharded",
                attention_implementations=("two_way", "three_way"),
                local_head_output_projection=False,
            ),
            ContextParallelLayout(
                attention_io_layout="replicated",
                attention_implementations=None,
                local_head_output_projection=True,
            ),
        ),
        sequence_execution_target=_ROOT_TARGET,
        sequence_execution_attribute="sequence_execution",
    ),
    tensor_parallel=None,
    ordering_constraints=(
        Order(before="decoder_context_parallel", after="decoder_activation_checkpoint"),
        Order(before="decoder_activation_checkpoint", after="decoder_compile"),
        Order(before="decoder_compile", after="decoder_fsdp"),
        Order(before="decoder_fsdp", after="vfm_method_compile"),
        Order(before="vfm_method_compile", after="root_fsdp"),
    ),
)
