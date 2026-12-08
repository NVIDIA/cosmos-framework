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

from unittest.mock import MagicMock, patch

import pytest

from cosmos_framework.configs.base.defaults.experimental.llm import LLMPretrainModelConfig
from cosmos_framework.trainer.pipelines.reasoner.llm import LLMPretrainModel

# ---------------------------------------------------------------------------
# dp_world_size property
# ---------------------------------------------------------------------------


def _skip_llm_pretrain_init(self: LLMPretrainModel, *args: object, **kwargs: object) -> None:
    del self, args, kwargs


def _make_uninitialized_llm_pretrain_model() -> LLMPretrainModel:
    """Build a minimal LLMPretrainModel without actually constructing the net."""
    cfg = LLMPretrainModelConfig(
        model_key="qwen3",
        config_path="cosmos_framework/model/reasoner/llm/qwen3/configs/Qwen3-0.6B.json",
    )
    with patch.object(LLMPretrainModel, "__init__", _skip_llm_pretrain_init):
        model = LLMPretrainModel.__new__(LLMPretrainModel)
    model.config = cfg
    model._parallel_dims = None
    return model


@pytest.mark.L0
@pytest.mark.CPU
class TestDpWorldSize:
    """dp_world_size should reflect the DP degree, not total world size."""

    def _make_model(self) -> LLMPretrainModel:
        """Build a minimal LLMPretrainModel without actually constructing the net."""
        return _make_uninitialized_llm_pretrain_model()

    def test_no_parallel_dims_no_dist_returns_1(self) -> None:
        model = self._make_model()
        with patch(
            "cosmos_framework.trainer.pipelines.reasoner.llm.torch.distributed.is_initialized",
            return_value=False,
        ):
            assert model.dp_world_size == 1

    def test_no_parallel_dims_falls_back_to_world_size(self) -> None:
        model = self._make_model()
        with (
            patch(
                "cosmos_framework.trainer.pipelines.reasoner.llm.torch.distributed.is_initialized",
                return_value=True,
            ),
            patch(
                "cosmos_framework.trainer.pipelines.reasoner.llm.torch.distributed.get_world_size",
                return_value=8,
            ),
        ):
            assert model.dp_world_size == 8

    def test_parallel_dims_dp_shard_only(self) -> None:
        """dp_replicate=1, dp_shard=4 → dp_world_size=4."""
        model = self._make_model()
        parallel_dims = MagicMock()
        parallel_dims.dp_shard = 4
        parallel_dims.dp_replicate = 1
        model._parallel_dims = parallel_dims
        assert model.dp_world_size == 4

    def test_parallel_dims_both_dimensions(self) -> None:
        """dp_replicate=2, dp_shard=4 → dp_world_size=8 (not total world_size if TP>1)."""
        model = self._make_model()
        parallel_dims = MagicMock()
        parallel_dims.dp_shard = 4
        parallel_dims.dp_replicate = 2
        model._parallel_dims = parallel_dims
        assert model.dp_world_size == 8

    def test_parallel_dims_takes_precedence_over_world_size(self) -> None:
        """Even if total world_size=16 (e.g. 8 DP × 2 TP), dp_world_size should be 8."""
        model = self._make_model()
        parallel_dims = MagicMock()
        parallel_dims.dp_shard = 4
        parallel_dims.dp_replicate = 2
        model._parallel_dims = parallel_dims
        with (
            patch(
                "cosmos_framework.trainer.pipelines.reasoner.llm.torch.distributed.is_initialized",
                return_value=True,
            ),
            patch(
                "cosmos_framework.trainer.pipelines.reasoner.llm.torch.distributed.get_world_size",
                return_value=16,
            ),
        ):
            assert model.dp_world_size == 8  # 4 * 2, not 16


@pytest.mark.L0
@pytest.mark.CPU
class TestLoadPretrainedUnsupported:
    """LLM models should not expose the VFM-only LoadPretrained hook."""

    def test_load_pretrained_model_if_needed_is_not_available(self) -> None:
        model = _make_uninitialized_llm_pretrain_model()

        assert not hasattr(model, "load_pretrained_model_if_needed")
