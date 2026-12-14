# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The replayed placeholder draws advance the default generator exactly as the original's ``torch.randn`` calls did."""

from __future__ import annotations

import pytest
import torch

from cosmos_framework.inference.preprocessing import legacy_rng

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("conditioned", [False, True])
def test_replay_advances_the_default_generator_like_the_original_placeholder_draws(conditioned: bool) -> None:
    torch.manual_seed(0)
    legacy_rng.replay_sample_data_placeholder_draws(2, "cpu", conditioned=conditioned)
    after_replay = torch.randn(8)
    torch.manual_seed(0)
    if conditioned:
        torch.randn(2, 512, 1024)  # vision.py:257, build_conditioned_video_batch (float32)
    torch.randn(2, 512, 1024, dtype=torch.bfloat16)  # inference.py:2306 under ``with torch.device(device)``
    after_original = torch.randn(8)
    assert torch.equal(after_replay, after_original)
    torch.manual_seed(0)
    legacy_rng.replay_sample_data_placeholder_draws(2, "cpu", conditioned=not conditioned)
    assert not torch.equal(torch.randn(8), after_replay)  # the conditioned draw is a real, separate advance
    assert legacy_rng.PLACEHOLDER_TEXT_EMBEDDING_SHAPE == (512, 1024)
