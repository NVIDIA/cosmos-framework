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

from __future__ import annotations

import pytest
import torch

from cosmos_framework.checkpoint.tokenizer_lidar import remap_checkpoint_state


@pytest.mark.L0
@pytest.mark.CPU
def test_checkpoint_key_remapping_ignores_training_state() -> None:
    state = {
        "model.network.encoder.weight": torch.ones(2, 2),
        "network.decoder.bias": torch.zeros(2),
        "ema.network-encoder-weight": torch.full((2, 2), 2.0),
        "iteration": 42,
    }
    remapped, ignored = remap_checkpoint_state(state, {"encoder.weight", "decoder.bias"})
    assert set(remapped) == {"encoder.weight", "decoder.bias"}
    torch.testing.assert_close(remapped["encoder.weight"], torch.ones(2, 2))  # [2,2]
    assert ignored == {"ema.network-encoder-weight", "iteration"}
