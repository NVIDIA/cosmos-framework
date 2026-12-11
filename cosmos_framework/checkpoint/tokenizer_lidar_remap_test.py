# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
