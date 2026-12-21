# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Configurable action input/output projectors."""

import math

import torch
import torch.nn.functional as F
from torch import nn

# isort: split
from cosmos_framework.model.common.domain_aware_linear import DomainAwareLinear
from cosmos_framework.model.mot.action_stream_projector import (
    ActionStreamProjectorConfig,
    SharedSlotActionLinear,
    resolve_action_stream_projector_config,
)

ACTION_IO_PROJECTOR_DOMAIN_AWARE = "domain_aware"
ACTION_IO_PROJECTOR_SHARED_WEIGHT_BIAS = "shared_weight_bias"
ACTION_IO_PROJECTOR_SHARED_WEIGHT_NO_BIAS = "shared_weight_no_bias"
# One bias-free Linear over the action streams' slots (``action_stream_projector.py``); needs an
# ``ActionStreamProjectorConfig``.
ACTION_IO_PROJECTOR_SHARED_SLOT_LINEAR = "shared_slot_linear"
ACTION_IO_PROJECTOR_TYPES = (
    ACTION_IO_PROJECTOR_DOMAIN_AWARE,
    ACTION_IO_PROJECTOR_SHARED_WEIGHT_BIAS,
    ACTION_IO_PROJECTOR_SHARED_WEIGHT_NO_BIAS,
    ACTION_IO_PROJECTOR_SHARED_SLOT_LINEAR,
)


class SharedWeightBiasLinear(nn.Module):
    r"""Linear layer with one global weight and one global bias.

    This layer computes ``y = linear(x, K_shared, b_shared)`` for every action
    token type. ``type_id`` is accepted but intentionally ignored for interface
    parity with the other action I/O projectors.
    """

    def __init__(self, input_size: int, output_size: int, num_types: int) -> None:
        super().__init__()
        if input_size <= 0 or output_size <= 0 or num_types <= 0:
            raise ValueError(
                "SharedWeightBiasLinear dimensions must be positive, got "
                f"input_size={input_size}, output_size={output_size}, num_types={num_types}."
            )

        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.num_types = int(num_types)
        self.num_domains = self.num_types

        self.weight = nn.Parameter(torch.empty(self.output_size, self.input_size))  # [O,I]
        self.bias = nn.Parameter(torch.empty(self.output_size))  # [O]
        self.initialize_action_parameters(1.0 / math.sqrt(self.input_size))

    def initialize_action_parameters(self, std: float) -> None:
        """Apply the shared Cosmos3 action-boundary initialization policy."""
        nn.init.trunc_normal_(self.weight, std=std, a=-3 * std, b=3 * std)  # [O,I]
        nn.init.zeros_(self.bias)  # [O]

    def forward(
        self, x: torch.Tensor, type_id: torch.LongTensor
    ) -> torch.Tensor:  # x: [B,I] or [B,T,I], returns [B,O] or [B,T,O]
        """Project rank-2 or rank-3 tokens without type-conditioned parameters."""
        if x.ndim not in (2, 3):
            raise ValueError(f"SharedWeightBiasLinear expected rank-2 or rank-3 input, got {tuple(x.shape)}.")
        return F.linear(x, self.weight, self.bias)  # [B,O] or [B,T,O]


class SharedWeightNoBiasLinear(nn.Module):
    r"""Linear layer with one global weight and no bias.

    This layer computes ``y = linear(x, K_shared)`` for every action token
    type. ``type_id`` is accepted but intentionally ignored for interface
    parity with the other action I/O projectors.
    """

    def __init__(self, input_size: int, output_size: int, num_types: int) -> None:
        super().__init__()
        if input_size <= 0 or output_size <= 0 or num_types <= 0:
            raise ValueError(
                "SharedWeightNoBiasLinear dimensions must be positive, got "
                f"input_size={input_size}, output_size={output_size}, num_types={num_types}."
            )

        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.num_types = int(num_types)
        self.num_domains = self.num_types

        self.weight = nn.Parameter(torch.empty(self.output_size, self.input_size))  # [O,I]
        self.initialize_action_parameters(1.0 / math.sqrt(self.input_size))

    def initialize_action_parameters(self, std: float) -> None:
        """Apply the shared Cosmos3 action-boundary initialization policy."""
        nn.init.trunc_normal_(self.weight, std=std, a=-3 * std, b=3 * std)  # [O,I]

    def forward(
        self, x: torch.Tensor, type_id: torch.LongTensor
    ) -> torch.Tensor:  # x: [B,I] or [B,T,I], returns [B,O] or [B,T,O]
        """Project rank-2 or rank-3 tokens without bias or type-conditioned parameters."""
        if x.ndim not in (2, 3):
            raise ValueError(f"SharedWeightNoBiasLinear expected rank-2 or rank-3 input, got {tuple(x.shape)}.")
        return F.linear(x, self.weight)  # [B,O] or [B,T,O]


def build_action_io_projector(
    projector_type: str,
    input_size: int,
    output_size: int,
    num_types: int,
    *,
    stream_config: ActionStreamProjectorConfig | None = None,
    to_hidden: bool | None = None,
) -> DomainAwareLinear | SharedWeightBiasLinear | SharedWeightNoBiasLinear | SharedSlotActionLinear:
    """Build a paired action encoder/decoder projection implementation.

    ``shared_slot_linear`` also needs ``stream_config`` and the direction (``to_hidden``: ``action2llm``, rows of width
    ``input_size`` into the hidden size ``output_size``; else ``llm2action``); its streams, not ``num_types``, set the ids
    it serves."""
    if projector_type == ACTION_IO_PROJECTOR_DOMAIN_AWARE:
        return DomainAwareLinear(input_size, output_size, num_types)
    if projector_type == ACTION_IO_PROJECTOR_SHARED_WEIGHT_BIAS:
        return SharedWeightBiasLinear(input_size, output_size, num_types)
    if projector_type == ACTION_IO_PROJECTOR_SHARED_WEIGHT_NO_BIAS:
        return SharedWeightNoBiasLinear(input_size, output_size, num_types)
    if projector_type == ACTION_IO_PROJECTOR_SHARED_SLOT_LINEAR:
        if to_hidden is None:
            raise ValueError("action_io_projector_type='shared_slot_linear' needs the projection direction (to_hidden)")
        streams = resolve_action_stream_projector_config(stream_config)
        hidden_size, padded_width = (output_size, input_size) if to_hidden else (input_size, output_size)
        return SharedSlotActionLinear(streams, hidden_size, padded_width, to_hidden=to_hidden)
    raise ValueError(
        f"Unsupported action_io_projector_type={projector_type!r}; expected one of {ACTION_IO_PROJECTOR_TYPES}."
    )
