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

"""Unit tests for the FSDP CPU-offload and compile settings in parallelize."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.distributed.fsdp import CPUOffloadPolicy, OffloadPolicy

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.model.mot.parallelize import (
    apply_compile,
    apply_fsdp,
    materialize_non_offloaded_state,
)
from cosmos_framework.runtime.mot_execution_bindings_test import parallelize_unified_mot

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class TestFSDPCPUOffload:
    @staticmethod
    def _model_with_two_layers() -> torch.nn.Module:
        layers = torch.nn.Module()
        layers.register_module("0", torch.nn.Linear(4, 4))
        layers.register_module("1", torch.nn.Linear(4, 4))
        inner = torch.nn.Module()
        inner.layers = layers
        model = torch.nn.Module()
        model.model = inner
        return model

    @pytest.mark.parametrize(
        ("cpu_offload", "inference_mode", "expected_policy"),
        [(False, False, OffloadPolicy), (False, True, OffloadPolicy), (True, True, CPUOffloadPolicy)],
    )
    def test_wraps_every_complete_block_with_selected_offload_policy(
        self,
        cpu_offload: bool,
        inference_mode: bool,
        expected_policy: type[OffloadPolicy],
    ) -> None:
        model = self._model_with_two_layers()
        parallel_dims = SimpleNamespace(
            fsdp_cpu_offload=cpu_offload,
            enable_inference_mode=inference_mode,
            fsdp_separate_reasoner_mlp=False,
        )
        mesh = object()

        with (
            patch(
                "cosmos_framework.model.mot.parallelize.fsdp_mesh",
                return_value=mesh,
            ),
            patch("cosmos_framework.model.mot.parallelize.fully_shard") as mock_shard,
            patch(
                "cosmos_framework.model.mot.parallelize.register_fsdp_forward_method"
            ) as mock_register,
        ):
            apply_fsdp(model, parallel_dims)

        blocks = list(model.model.layers.children())
        assert mock_shard.call_count == len(blocks)
        assert mock_register.call_count == len(blocks)
        for index, (block, call) in enumerate(zip(blocks, mock_shard.call_args_list, strict=True)):
            assert call.kwargs["module"] is block
            assert call.kwargs["mesh"] is mesh
            assert isinstance(call.kwargs["offload_policy"], expected_policy)
            # Only the last block skips its post-forward reshard, and only in training: inference
            # (with or without CPU offload) never runs the backward that the gathered block serves.
            expected_reshard = cpu_offload or inference_mode or index < len(blocks) - 1
            assert call.kwargs["reshard_after_forward"] is expected_reshard
            assert getattr(block, "_fsdp_cpu_offloaded") is cpu_offload

    def test_separate_reasoner_mlp_keeps_resharding_after_forward(self) -> None:
        model = self._model_with_two_layers()
        for block in model.model.layers.children():
            block.mlp = torch.nn.Linear(4, 4)
        # ParallelDims accepts fsdp_separate_reasoner_mlp only in inference mode.
        parallel_dims = SimpleNamespace(
            fsdp_cpu_offload=False, enable_inference_mode=True, fsdp_separate_reasoner_mlp=True
        )

        with (
            patch(
                "cosmos_framework.model.mot.parallelize.fsdp_mesh",
                return_value=object(),
            ),
            patch("cosmos_framework.model.mot.parallelize.fully_shard") as mock_shard,
            patch("cosmos_framework.model.mot.parallelize.register_fsdp_forward_method"),
        ):
            apply_fsdp(model, parallel_dims)

        blocks = list(model.model.layers.children())
        reshard_by_module = {
            id(call.kwargs["module"]): call.kwargs["reshard_after_forward"] for call in mock_shard.call_args_list
        }
        assert reshard_by_module == {
            id(blocks[0].mlp): True,
            id(blocks[0]): True,
            id(blocks[1].mlp): True,
            id(blocks[1]): True,
        }

    def test_materializes_meta_blocks_before_fsdp_wrapping(self) -> None:
        with torch.device("meta"):
            model = self._model_with_two_layers()
        first_block = model.model.layers.get_submodule("0")
        first_block.register_buffer("positions", torch.arange(3))  # [3]
        parallel_dims = SimpleNamespace(
            fsdp_cpu_offload=True, enable_inference_mode=True, fsdp_separate_reasoner_mlp=False
        )
        mesh = SimpleNamespace(device_type="cpu")
        blocks = list(model.model.layers.children())
        wrapped_blocks: list[torch.nn.Module] = []

        def record_wrap_order(*, module: torch.nn.Module, **_: object) -> None:
            block_index = len(wrapped_blocks)
            assert module is blocks[block_index]
            assert all(not parameter.is_meta for parameter in module.parameters())
            for future_block in blocks[block_index + 1 :]:
                assert all(parameter.is_meta for parameter in future_block.parameters())
            wrapped_blocks.append(module)

        with (
            patch(
                "cosmos_framework.model.mot.parallelize.fsdp_mesh",
                return_value=mesh,
            ),
            patch(
                "cosmos_framework.model.mot.parallelize.fully_shard",
                side_effect=record_wrap_order,
            ),
            patch("cosmos_framework.model.mot.parallelize.register_fsdp_forward_method"),
        ):
            apply_fsdp(model, parallel_dims)

        assert wrapped_blocks == blocks
        for block in blocks:
            assert all(parameter.device.type == "cpu" for parameter in block.parameters())
        assert torch.equal(first_block.positions, torch.arange(3))

    def test_materializes_remaining_state_without_revisiting_offloaded_blocks(self) -> None:
        root = torch.nn.Module()
        root.register_parameter("root_weight", torch.nn.Parameter(torch.empty(2, 2, device="meta")))
        block = torch.nn.Module()
        block.register_parameter("weight", torch.nn.Parameter(torch.ones(3, 2)))  # [3,2]
        block.register_buffer("positions", torch.arange(3))  # [3]
        setattr(block, "_fsdp_cpu_offloaded", True)
        root.register_module("block", block)

        materialize_non_offloaded_state(root, device="cpu")

        assert root.root_weight.device.type == "cpu"
        assert block.weight.device.type == "cpu"
        assert torch.equal(block.weight, torch.ones(3, 2))
        assert torch.equal(block.positions, torch.arange(3))

    def test_compile_runs_before_fsdp_wrapping(self) -> None:
        calls: list[str] = []
        model = torch.nn.Module()
        compile_config = SimpleNamespace(enabled=True)
        parallel_dims = SimpleNamespace(cp_enabled=False, dp_enabled=True, fsdp_separate_reasoner_mlp=False)

        with (
            patch(
                "cosmos_framework.model.mot.parallelize.apply_ac",
                side_effect=lambda *_: calls.append("ac"),
            ),
            patch(
                "cosmos_framework.model.mot.parallelize.apply_compile",
                side_effect=lambda *_, **__: calls.append("compile"),
            ),
            patch(
                "cosmos_framework.model.mot.parallelize.apply_fsdp",
                side_effect=lambda *_: calls.append("fsdp"),
            ),
        ):
            parallelize_unified_mot(model, parallel_dims, compile_config, ActivationCheckpointingConfig(mode="none"))

        assert calls == ["ac", "compile", "fsdp"]


class TestCudaGraphScope:
    """``cuda_graph_scope`` decides whether inductor's CUDA-graph trees wrap each block.

    With scope "forward" the AR loop captures one explicit graph around the whole forward, and a
    capture cannot nest the per-block graph trees, so only block scope enables their compile options.
    """

    @staticmethod
    def _model_with_one_layer() -> torch.nn.Module:
        block = torch.nn.Identity()
        layers = torch.nn.Module()
        layers.register_module("0", block)
        inner = torch.nn.Module()
        inner.layers = layers
        model = torch.nn.Module()
        model.model = inner
        return model

    @pytest.mark.parametrize(
        ("use_cuda_graphs", "scope", "expected_graph_trees"),
        [(True, "block", True), (True, "forward", False), (False, "block", False), (False, "forward", False)],
    )
    def test_block_scope_alone_uses_reduce_overhead(
        self, use_cuda_graphs: bool, scope: str, expected_graph_trees: bool
    ) -> None:
        model = self._model_with_one_layer()
        seen_options: list[dict[str, object]] = []

        def fake_compile(block: torch.nn.Module, **kwargs: object) -> torch.nn.Module:
            assert kwargs["mode"] == ("reduce-overhead" if expected_graph_trees else None)
            options = kwargs["options"] or {}
            assert isinstance(options, dict)
            seen_options.append(options)
            return block

        with patch("cosmos_framework.model.mot.parallelize.torch.compile", fake_compile):
            apply_compile(model, CompileConfig(enabled=True, use_cuda_graphs=use_cuda_graphs, cuda_graph_scope=scope))

        assert len(seen_options) == 1
        assert "triton.cudagraphs" not in seen_options[0]
        assert "emulate_precision_casts" not in seen_options[0]

    @pytest.mark.parametrize("scope", ["block", "forward"])
    def test_forward_scope_forces_static_shapes(self, scope: str) -> None:
        model = self._model_with_one_layer()
        seen_dynamic: list[object] = []

        def fake_compile(block, **kwargs):
            seen_dynamic.append(kwargs["dynamic"])
            return block

        with patch("cosmos_framework.model.mot.parallelize.torch.compile", fake_compile):
            apply_compile(
                model, CompileConfig(enabled=True, use_cuda_graphs=True, cuda_graph_scope=scope, compile_dynamic=True)
            )

        # Symbolic shapes stage Python floats through pinned host memory inside the compiled wrapper,
        # which a whole-forward capture would replay from freed memory; forward scope pins static shapes.
        assert seen_dynamic == [scope == "block"]

    def test_scope_is_validated_and_defaults_to_block(self) -> None:
        assert CompileConfig().cuda_graph_scope == "block"
        with pytest.raises(ValueError):
            CompileConfig(cuda_graph_scope="whole")  # type: ignore[arg-type]
