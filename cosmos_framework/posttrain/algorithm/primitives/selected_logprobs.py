# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Log-probabilities of selected targets at kept positions, without fp32 [K,V] logits held whole.

A replayed agent segment may hold tens of thousands of sampled tokens. Only their predicting positions
reach the LM head (``logits_to_keep``), and the fp32 log-softmax of those logits at the sampling temperature
is formed one chunk of positions at a time and recomputed in backward, so neither the fp32 logits nor the
log-probabilities of a whole segment are ever materialized at once. The engine's processed logprobs are the
same ``log_softmax(logits / temperature)`` in fp32 (``serving/sampling.py``). Shared by the agent GRPO and PPO
objectives.
"""

from __future__ import annotations

import torch

# Positions per fp32 log-softmax chunk: [2048, 248k-vocab] is 2 GiB, recomputed in backward.
LOGPROB_CHUNK_POSITIONS = 2048


def _chunk_logprobs(logits: torch.Tensor, targets: torch.Tensor, temperature: float) -> torch.Tensor:  # [C,V], [C]
    return torch.log_softmax(logits.float() / temperature, dim=-1).gather(-1, targets[:, None]).squeeze(-1)  # [C]


def target_logprobs(logits: torch.Tensor, targets: torch.Tensor, temperature: float) -> torch.Tensor:
    """log p_T(target) per kept position ([K,V], [K] -> [K] fp32), one checkpointed chunk of positions at a time."""
    from torch.utils.checkpoint import checkpoint

    chunks = zip(logits.split(LOGPROB_CHUNK_POSITIONS), targets.split(LOGPROB_CHUNK_POSITIONS), strict=True)
    return torch.cat([checkpoint(_chunk_logprobs, part, ids, temperature, use_reentrant=False) for part, ids in chunks])


__all__ = ["LOGPROB_CHUNK_POSITIONS", "target_logprobs"]
