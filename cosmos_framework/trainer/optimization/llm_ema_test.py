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

"""Unit tests for shared LLM model lifecycle helpers."""

import pytest

from cosmos_framework.configs.base.defaults.experimental.llm import LLMBaseModelConfig, LLMEmaConfig
from cosmos_framework.trainer.optimization.ema import llm_ema_beta, set_up_llm_ema_decay
from cosmos_framework.trainer.pipelines.reasoner.llm import LLMPretrainModel

pytestmark = pytest.mark.L0


def _make_uninitialized_model(ema_config: LLMEmaConfig) -> LLMPretrainModel:
    model = object.__new__(LLMPretrainModel)
    model.config = LLMBaseModelConfig(ema=ema_config)
    set_up_llm_ema_decay(model)
    return model


def test_power_ema_beta_keeps_existing_schedule() -> None:
    model = _make_uninitialized_model(LLMEmaConfig(enabled=True, rate=0.10, iteration_shift=0))

    assert llm_ema_beta(model, 1000) == pytest.approx(0.9920981471030854)


def test_fixed_ema_beta_returns_configured_decay() -> None:
    ema_config = LLMEmaConfig(enabled=True, decay_type="fixed", fixed_decay=0.9999)
    model = _make_uninitialized_model(ema_config)

    assert llm_ema_beta(model, 0) == pytest.approx(0.9999)
    assert llm_ema_beta(model, 1000) == pytest.approx(0.9999)


def test_invalid_fixed_ema_decay_raises() -> None:
    ema_config = LLMEmaConfig(enabled=True, decay_type="fixed", fixed_decay=1.0)
    model = object.__new__(LLMPretrainModel)
    model.config = LLMBaseModelConfig(ema=ema_config)

    with pytest.raises(ValueError, match="fixed_decay"):
        set_up_llm_ema_decay(model)
