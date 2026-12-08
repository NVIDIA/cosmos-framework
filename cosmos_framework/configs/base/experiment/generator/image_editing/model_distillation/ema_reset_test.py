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

"""The requested EMA reset copies once and preserves same-experiment recovery."""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.configs.base.experiment.generator.image_editing.model_distillation.ema_reset import (
    initialize_ema,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_reset_and_recovery_preserve_the_requested_states() -> None:
    regular = torch.nn.Linear(2, 2)
    ema = torch.nn.Linear(2, 2)
    regular.register_buffer("counter", torch.tensor([7]))  # [1]
    ema.register_buffer("counter", torch.tensor([0]))  # [1]
    model = SimpleNamespace(
        net=regular,
        net_ema=ema,
        config=SimpleNamespace(ema=SimpleNamespace(iteration_shift=-741260)),
        net_ema_worker=SimpleNamespace(
            copy_to=lambda src_model, tgt_model: tgt_model.load_state_dict(src_model.state_dict())
        ),
    )
    receipt = initialize_ema(model, 741260, warm_start=True)
    assert receipt["local_ema_equals_regular"]
    assert all(torch.equal(value, ema.state_dict()[key]) for key, value in regular.state_dict().items())
    with torch.no_grad():
        regular.weight.add_(1)  # [2,2]
    saved = ema.weight.detach().clone()  # [2,2]
    for iteration in (746260, 767260, 779260, 781260):
        assert initialize_ema(model, iteration, warm_start=False)["saved_ema_preserved"]
        assert torch.equal(ema.weight, saved)
    with pytest.raises(ValueError, match="only at production"):
        initialize_ema(model, 746260, warm_start=True)
