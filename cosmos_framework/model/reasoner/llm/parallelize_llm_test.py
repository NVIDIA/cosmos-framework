# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU-only tests for LLM parallelization helpers."""

from unittest.mock import MagicMock, patch

import pytest
import torch.nn as nn

from cosmos_framework.model.reasoner.llm.parallelize import apply_fsdp


class ShardBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(2, 2)


class OtherBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(2, 2)


class NoSplitModel(nn.Module):
    _no_split_modules = ("ShardBlock",)

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([ShardBlock(), OtherBlock(), ShardBlock()])
        self.head = nn.Linear(2, 2)


class NoSplitMissingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([ShardBlock()])


@pytest.mark.L0
@pytest.mark.CPU
class TestApplyFsdp:
    def test_apply_fsdp_uses_no_split_modules(self) -> None:
        model = NoSplitModel()
        parallel_dims = MagicMock()
        parallel_dims.dp_mesh = object()
        sharded_modules: list[nn.Module] = []

        def fake_fully_shard(module: nn.Module, *, mesh: object) -> None:
            assert mesh is parallel_dims.dp_mesh
            sharded_modules.append(module)

        with patch("cosmos_framework.model.reasoner.llm.parallelize.fully_shard", fake_fully_shard):
            apply_fsdp(model, parallel_dims)

        assert sharded_modules == [model.layers[2], model.layers[0], model]

    def test_apply_fsdp_requires_no_split_modules(self) -> None:
        model = NoSplitMissingModel()
        parallel_dims = MagicMock()
        parallel_dims.dp_mesh = object()

        with pytest.raises(ValueError, match="_no_split_modules"):
            apply_fsdp(model, parallel_dims)
