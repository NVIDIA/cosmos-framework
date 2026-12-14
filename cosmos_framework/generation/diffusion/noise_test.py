# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Direct original of ``interpolate_latent_noise`` from ``tests/test_latent_denoising.py``."""

import pytest
import torch

from cosmos_framework.generation.diffusion.noise import interpolate_latent_noise

pytestmark = [pytest.mark.L0]


def test_interpolate_latent_noise_uses_one_level_per_sample() -> None:
    clean = torch.tensor(  # [4,2]
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0],
        ]
    )
    noise = torch.tensor(  # [4,2]
        [
            [-1.0, -2.0],
            [-3.0, -4.0],
            [-5.0, -6.0],
            [-7.0, -8.0],
        ]
    )
    corruption_level = torch.tensor([0.0, 0.25])  # [2]
    batch_indices = torch.tensor([0, 0, 1, 1])  # [4]

    actual = interpolate_latent_noise(clean, noise, corruption_level, batch_indices)  # [4,2]
    expected = torch.stack(  # [4,2]
        [
            clean[0],
            clean[1],
            0.75 * clean[2] + 0.25 * noise[2],
            0.75 * clean[3] + 0.25 * noise[3],
        ]
    )

    torch.testing.assert_close(actual, expected)
