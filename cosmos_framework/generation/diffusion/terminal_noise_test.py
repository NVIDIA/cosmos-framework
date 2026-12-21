# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest
import torch

from cosmos_framework.generation.diffusion.terminal_noise import (
    TERMINAL_NOISE_SEED_OFFSETS,
    place_terminal_noise_mass,
    terminal_noise_generator,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_probability_zero_leaves_the_draws_and_the_global_rng_untouched() -> None:
    sigmas = torch.rand(6, 1)  # [B,1]
    state = torch.random.get_rng_state()
    timesteps, out = place_terminal_noise_mass(sigmas, 0.0, 1000)
    assert torch.equal(out, sigmas)
    assert torch.equal(timesteps, sigmas * 1000)
    assert torch.equal(torch.random.get_rng_state(), state)


def test_a_hit_moves_the_whole_row_to_the_terminal_step() -> None:
    sigmas = torch.rand(5, 4) * 0.5  # [B,T]: diffusion-forcing rows
    timesteps, out = place_terminal_noise_mass(sigmas, 1.0, 1000)
    assert torch.equal(out, torch.ones(5, 4))
    assert torch.equal(timesteps, torch.full((5, 4), 1000.0))


def test_one_coin_per_sample_at_the_requested_rate() -> None:
    generator = torch.Generator().manual_seed(0)
    _, out = place_terminal_noise_mass(torch.full((20_000, 3), 0.25), 0.02, 1000, generator)
    hit = out.eq(1.0)
    assert torch.equal(hit.all(dim=1), hit.any(dim=1))  # a row moves together
    assert 0.015 < hit.all(dim=1).float().mean().item() < 0.025


def test_probabilities_outside_the_unit_interval_are_refused() -> None:
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        place_terminal_noise_mass(torch.rand(2, 1), 1.5, 1000)


def test_the_deterministic_generator_is_seeded_per_iteration_and_modality() -> None:
    # Set both states explicitly and restore the caller's: another test may have left deterministic mode on.
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        assert terminal_noise_generator(3, "action") is None  # deterministic mode off: the global RNG
        torch.use_deterministic_algorithms(True)
        generator = terminal_noise_generator(3, "action")
        assert generator is not None and generator.initial_seed() == 3 * 65536 + TERMINAL_NOISE_SEED_OFFSETS["action"]
        assert terminal_noise_generator(None, "video") is None
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)
