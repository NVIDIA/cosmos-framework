# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Training-state RNG capture works without starting a CUDA runtime."""

import random

import numpy as np
import pytest
import torch

from cosmos_framework.runtime.device import get_rand_state_dict, set_rand_state_dict

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_cpu_rng_checkpoint_restores_all_host_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    original = get_rand_state_dict()
    try:
        state = get_rand_state_dict()
        assert "torch_cuda" not in state
        expected_torch = torch.rand(4)  # [4]
        expected_numpy = np.random.random(4)  # [4]
        expected_python = random.random()

        set_rand_state_dict(state)

        torch.testing.assert_close(torch.rand(4), expected_torch, rtol=0, atol=0)  # [4]
        np.testing.assert_array_equal(np.random.random(4), expected_numpy)  # [4]
        assert random.random() == expected_python

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        with pytest.raises(KeyError, match="torch_cuda"):
            set_rand_state_dict(state)
    finally:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        set_rand_state_dict(original)
