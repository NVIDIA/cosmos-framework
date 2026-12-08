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

"""CPU-only unit tests for LLMPretrainModel utilities."""

from collections.abc import Callable
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from cosmos_framework.configs.base.defaults.experimental.llm import LLMBaseModelConfig
from cosmos_framework.runtime.manifests.llm import build_net
from cosmos_framework.trainer.pipelines.reasoner.llm import LLMPretrainModel


class _DummyNet(nn.Module):
    """Tiny module whose ``to_empty`` is CUDA-free for lifecycle unit tests."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity()])
        self.materialized_device: str | None = None

    def to_empty(self, *, device: str | torch.device, recurse: bool = True) -> "_DummyNet":
        del recurse
        self.materialized_device = str(device)
        return self


class _BuildNetModel(LLMPretrainModel):
    """Minimal LLMBaseModel subclass for build_net lifecycle tests."""

    initialized_weights: bool
    registered_buffers: bool

    def build_meta_net(self, dtype: torch.dtype) -> tuple[nn.Module, Callable[[nn.Module], nn.ModuleList]]:
        del dtype
        net = _DummyNet()

        def get_layers(model: nn.Module) -> nn.ModuleList:
            layers = getattr(model, "layers")
            if not isinstance(layers, nn.ModuleList):
                raise TypeError(f"Expected nn.ModuleList layers, got {type(layers).__name__}.")
            return layers

        return net, get_layers

    def initialize_or_load_weights(self, net: nn.Module) -> None:
        del net
        self.initialized_weights = True

    def register_training_buffers(self, net: nn.Module) -> None:
        del net
        self.registered_buffers = True


def _make_build_net_model() -> _BuildNetModel:
    model = _BuildNetModel.__new__(_BuildNetModel)
    model.config = LLMBaseModelConfig()
    model.log_prefix = "BuildNetTest"
    model._parallel_dims = MagicMock()
    model._parallel_dims.dp_shard_enabled = True
    model._parallel_dims.dp_replicate_enabled = False
    model._parallel_dims.dp_shard = 4
    model._parallel_dims.dp_replicate = 1
    model.initialized_weights = False
    model.registered_buffers = False
    return model


@pytest.mark.L0
@pytest.mark.CPU
class TestBuildNetFsdpOrdering:
    """build_net should pass parallel_dims into meta-stage parallelization."""

    def test_meta_fsdp_path_passes_parallel_dims_to_parallelize_llm(self) -> None:
        model = _make_build_net_model()
        calls: dict[str, object] = {}

        def fake_parallelize_llm(
            net: nn.Module,
            get_transformer_layers: Callable[[nn.Module], nn.ModuleList],
            parallel_dims: object | None,
            config: object,
        ) -> nn.Module:
            del get_transformer_layers, config
            calls["parallelize_dims"] = parallel_dims
            return net

        with patch(
            "cosmos_framework.model.reasoner.llm.parallelize.parallelize_llm", fake_parallelize_llm
        ):
            net = build_net(model, dtype=torch.float32)

        assert calls["parallelize_dims"] is model._parallel_dims
        assert isinstance(net, _DummyNet)
        assert net.materialized_device == "cuda"
        assert model.initialized_weights
        assert model.registered_buffers
