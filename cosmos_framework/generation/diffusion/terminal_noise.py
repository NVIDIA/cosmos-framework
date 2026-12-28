# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""A terminal-noise mass on the training noise levels.

The training sampler draws ``sigma`` from a continuous distribution and so never places a draw exactly at the terminal
step ``sigma = 1`` (pure noise), the level inference starts from. CAM UVA's scheduler moves a share of its draws there
(``training_sigma_endpoint_prob`` / ``action_training_sigma_endpoint_prob``); :func:`place_terminal_noise_mass` does the
same to the framework's draws: with probability ``p`` per sample, the sample's row (all its frames together under
diffusion forcing) is set to ``sigma = 1``; every other draw keeps its value exactly. ``p = 0`` draws no coin, so the
noise levels and every RNG stream are unchanged.

Deterministic mode: the coins come from their own CPU generator seeded from ``(iteration, rank)`` with one offset per
modality, beside the sigma (``+0``) and noise (``+32768``) seeds of the same scheme.
"""

import torch

# Seed offsets of the terminal coins in deterministic mode (sigma draws: iteration * 65536 + rank; noise: + 32768).
TERMINAL_NOISE_SEED_OFFSETS: dict[str, int] = {"video": 16384, "image": 20480, "action": 24576}


def terminal_noise_generator(iteration: int | None, modality: str) -> torch.Generator | None:
    """The coins' own CPU generator in deterministic mode (seeded from the iteration, rank and modality), else ``None``
    (the global RNG)."""
    if iteration is None or not torch.are_deterministic_algorithms_enabled():
        return None
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    return torch.Generator().manual_seed(iteration * 65536 + rank + TERMINAL_NOISE_SEED_OFFSETS[modality])


def place_terminal_noise_mass(
    sigmas: torch.Tensor, probability: float, num_train_timesteps: int, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """With ``probability`` per sample (row of ``sigmas``, ``[B,1]`` or ``[B,T]``), set the row to ``sigma = 1``; return
    ``(timesteps, sigmas)`` with ``timesteps = sigmas * num_train_timesteps``, so untouched rows keep their exact values."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"the terminal-noise probability must lie in [0, 1], got {probability}")
    if probability > 0.0:
        hit = torch.rand((sigmas.shape[0], 1), generator=generator) < probability  # [B,1], broadcast over the frames
        sigmas = torch.where(hit.to(sigmas.device), torch.ones_like(sigmas), sigmas)
    return sigmas * num_train_timesteps, sigmas
