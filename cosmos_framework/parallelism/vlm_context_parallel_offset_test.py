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

"""CP input-offset normalization and combined compiled-decoder guard regression."""

import importlib
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch._dynamo.backends.registry import lookup_backend
from torch.utils.checkpoint import checkpoint

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def owners() -> tuple[ModuleType, ModuleType]:
    return (
        importlib.import_module("cosmos_framework.parallelism.vlm_context_parallel"),
        importlib.import_module("cosmos_framework.model.attention.cudnn.checks"),
    )


def shard(cp: ModuleType, hidden: torch.Tensor, rank: int, clone_embeddings: bool) -> torch.Tensor:
    with (
        patch("torch.distributed.get_world_size", return_value=4),
        patch("torch.distributed.get_rank", return_value=rank),
    ):
        result = cp.shard_decoder_inputs(
            {"inputs_embeds": hidden, "position_ids": torch.arange(hidden.shape[1]).reshape(1, -1)},
            MagicMock(),
            position_axes=None,
            clone_embeddings=clone_embeddings,
        )
    return result["inputs_embeds"]


@pytest.mark.parametrize("offset", [0, 1, 17, 4096])
@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("clone_embeddings", [False, True])
def test_cp_offset_values_gradients_and_copy_policy(
    owners: tuple[ModuleType, ModuleType], offset: int, rank: int, clone_embeddings: bool
) -> None:
    cp, _ = owners
    base = torch.randn(offset + 48, requires_grad=True)
    hidden = base[offset:].view(1, 16, 3)
    local = shard(cp, hidden, rank, clone_embeddings)
    section = slice(rank * 4, (rank + 1) * 4)
    assert local.storage_offset() == 0 and local.is_contiguous()
    torch.testing.assert_close(local, hidden[:, section])
    same_storage = local.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
    assert not same_storage
    assert local._base is None
    local.square().sum().backward()
    expected = torch.zeros_like(base)
    start = offset + rank * 12
    expected[start : start + 12] = 2 * base.detach()[start : start + 12]
    torch.testing.assert_close(base.grad, expected)


def test_combined_fixes_reuse_checkpointed_graph(owners: tuple[ModuleType, ModuleType]) -> None:
    cp, checks = owners
    graphs: list[torch.fx.GraphModule] = []

    def backend(graph: torch.fx.GraphModule, examples: list[torch.Tensor]) -> Any:
        graphs.append(graph)
        return lookup_backend("aot_eager")(graph, examples)

    def block(x: torch.Tensor) -> torch.Tensor:
        shape = torch.Size((1, x.shape[1] - 3, 8, 128))
        eligible = checks.cudnn_attention_check(
            query_shape=shape,
            key_shape=shape,
            value_shape=shape,
            dtype=torch.bfloat16,
            device=torch.device("cuda"),
            requires_grad=True,
            is_causal=True,
            causal_type=checks.CausalType.TopLeft,
            is_varlen=True,
        )
        return x.cos() if eligible else x.sin()

    def decoder(x: torch.Tensor) -> torch.Tensor:
        return checkpoint(block, x, use_reentrant=False)

    torch._dynamo.reset()
    try:
        with patch.object(checks, "CUDNN_SUPPORTED", True):
            compiled = torch.compile(decoder, backend=backend, fullgraph=True, dynamic=True)
            # Change CP rank, initial offset, and derived attention-tail length.
            for local_length in (5, 4, 6):
                for offset in (0, 1, 17, 4096):
                    for rank in range(4):
                        count = 4 * local_length * 3
                        base = torch.randn(offset + count, requires_grad=True)
                        hidden = base[offset:].view(1, 4 * local_length, 3)
                        local = shard(cp, hidden, rank, False)
                        assert local.storage_offset() == 0
                        actual = compiled(local)
                        torch.testing.assert_close(actual, local.sin())
                        actual.sum().backward()
                        expected = torch.zeros_like(base)
                        start = offset + rank * local_length * 3
                        expected[start : start + local_length * 3] = base.detach()[
                            start : start + local_length * 3
                        ].cos()
                        torch.testing.assert_close(base.grad, expected)
            assert len(graphs) == 1
    finally:
        torch._dynamo.reset()
