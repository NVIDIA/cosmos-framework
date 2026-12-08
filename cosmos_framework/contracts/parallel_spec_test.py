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

"""Consumer type checks for declarative parallelism metadata."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Literal

import pytest
import torch

from cosmos_framework.contracts import model as contracts

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


if TYPE_CHECKING:

    @dataclass(frozen=True)
    class ModelTarget:
        module_types: tuple[type[torch.nn.Module], ...]
        selector: Callable[[torch.nn.Module], bool] | None

    @dataclass(frozen=True)
    class CompileTarget:
        target: ModelTarget
        methods: tuple[str, ...]
        fullgraph: bool
        dynamic: bool | Literal["compile_dynamic"]

    @dataclass(frozen=True)
    class Layout:
        attention_io_layout: Literal["sequence_sharded", "replicated"]
        attention_implementations: tuple[str, ...] | None
        local_head_output_projection: bool

    def accept_model_declarations(
        target: ModelTarget,
        decoder: CompileTarget,
        methods: CompileTarget,
        sharded: Layout,
        replicated: Layout,
    ) -> tuple[
        contracts.ModuleTargetSpec,
        tuple[contracts.CompileTargetSpec, ...],
        tuple[contracts.ContextParallelLayoutSpec, ...],
    ]:
        """Immutable structural providers satisfy nested views without casts or Any."""
        return target, (decoder, methods), (sharded, replicated)

    def consume_parallel_spec(spec: contracts.ParallelSpec, module: torch.nn.Module) -> None:
        """RF-023 can independently resolve each target without an executable plan."""
        ac = spec.activation_checkpoint
        if ac is not None:
            classes: tuple[type[torch.nn.Module], ...] = ac.target.module_types
            selector: Callable[[torch.nn.Module], bool] | None = ac.target.selector
            if selector is not None:
                selected: bool = selector(module)
                assert selected or isinstance(module, classes)

        for target in spec.compile:
            methods: tuple[str, ...] = target.methods
            dynamic: bool | Literal["compile_dynamic"] = target.dynamic
            fullgraph: bool = target.fullgraph
            assert methods or dynamic or fullgraph

        fsdp = spec.fsdp
        if fsdp is not None:
            leaf_methods: tuple[str, ...] = fsdp.decoder_forward_methods
            root_methods: tuple[str, ...] = fsdp.root_forward_methods
            shared_policy: bool = fsdp.share_mixed_precision_policy
            assert leaf_methods or root_methods or shared_policy

        cp = spec.context_parallel
        if cp is not None:
            installation: str = cp.sequence_execution_attribute
            for layout in cp.layouts:
                mode: Literal["sequence_sharded", "replicated"] = layout.attention_io_layout
                implementations: tuple[str, ...] | None = layout.attention_implementations
                projection: bool = layout.local_head_output_projection
                assert installation or mode or implementations or projection

        for order in spec.ordering_constraints:
            before: contracts.ParallelStage = order.before
            after: contracts.ParallelStage = order.after
            assert before != after


@pytest.mark.parametrize(
    ("name", "fields"),
    [
        ("ModuleTargetSpec", ("module_types", "selector")),
        ("ActivationCheckpointSpec", ("target",)),
        ("CompileTargetSpec", ("target", "methods", "fullgraph", "dynamic")),
        (
            "FSDPSpec",
            (
                "decoder_target",
                "root_target",
                "decoder_forward_methods",
                "root_forward_methods",
                "share_mixed_precision_policy",
            ),
        ),
        (
            "ContextParallelLayoutSpec",
            ("attention_io_layout", "attention_implementations", "local_head_output_projection"),
        ),
        (
            "ContextParallelSpec",
            ("attention_target", "layouts", "sequence_execution_target", "sequence_execution_attribute"),
        ),
        ("PassOrder", ("before", "after")),
        (
            "ParallelSpec",
            ("activation_checkpoint", "compile", "fsdp", "context_parallel", "tensor_parallel", "ordering_constraints"),
        ),
    ],
)
def test_parallelism_consumer_cannot_replace_model_metadata(name: str, fields: tuple[str, ...]) -> None:
    """Metadata exposes read-only properties instead of writable protocol attributes."""
    declaration = getattr(contracts, name, None)
    assert declaration is not None, f"Missing strategy-specific declaration: {name}"
    for field in fields:
        descriptor: object = getattr(declaration, field, None)
        assert isinstance(descriptor, property), f"{name}.{field} must be a read-only view"
        assert descriptor.fset is None
