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

"""Gemma4 DiT block adapters."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from cosmos_framework.model.reasoner.llm.experimental.gemma4.configuration_gemma4 import (
    Gemma4TextConfig,
)
from cosmos_framework.model.reasoner.llm.experimental.gemma4.gemma4 import Gemma4TextDecoderLayer


def _modulate_rmsnorm_output(
    hidden_states: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:  # hidden_states: [B,N,H], shift: [B,H], scale: [B,H], returns [B,N,H]
    return hidden_states * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)  # [B,N,H]


def _zero_linear(linear: nn.Linear) -> None:
    nn.init.zeros_(linear.weight)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


class Gemma4DiTBlock(Gemma4TextDecoderLayer):
    """Gemma4 decoder block with DiT adaLN-zero conditioning."""

    def __init__(self, config: Gemma4TextConfig, layer_idx: int) -> None:
        super().__init__(config=config, layer_idx=layer_idx)
        self.attention_type = "full_attention"
        self.self_attn.is_causal = False
        self.self_attn.sliding_window = None
        self.self_attn.is_sliding = False
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(config.hidden_size, 6 * config.hidden_size, bias=True),
        )

    def init_adaln_weights(self) -> None:
        _zero_linear(self.adaLN_modulation[-1])

    def forward(
        self,
        hidden_states: torch.Tensor,
        cond: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        output_attentions: bool = False,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:  # hidden_states: [B,N,H], cond: [B,H], returns ([B,N,H], optional)
        if position_embeddings is None:
            raise ValueError("Gemma4DiTBlock requires 2D RoPE position_embeddings.")

        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(cond).chunk(
            6, dim=1
        )  # [B,H] each

        residual = hidden_states  # [B,N,H]
        hidden_states = self.input_layernorm(hidden_states)  # [B,N,H]
        hidden_states = _modulate_rmsnorm_output(hidden_states, shift_attn, scale_attn)  # [B,N,H]
        hidden_states, self_attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            **kwargs,
        )  # [B,N,H], optional
        hidden_states = self.post_attention_layernorm(hidden_states)  # [B,N,H]
        hidden_states = residual + gate_attn.unsqueeze(1) * hidden_states  # [B,N,H]

        residual = hidden_states  # [B,N,H]
        hidden_states = self.pre_feedforward_layernorm(hidden_states)  # [B,N,H]
        hidden_states = _modulate_rmsnorm_output(hidden_states, shift_mlp, scale_mlp)  # [B,N,H]
        hidden_states = self.mlp(hidden_states)  # [B,N,H]
        hidden_states = self.post_feedforward_layernorm(hidden_states)  # [B,N,H]
        hidden_states = residual + gate_mlp.unsqueeze(1) * hidden_states  # [B,N,H]
        hidden_states = hidden_states * self.layer_scalar  # [B,N,H]

        outputs: tuple[torch.Tensor, torch.Tensor | None] = (hidden_states, None)
        if output_attentions:
            outputs = (hidden_states, self_attn_weights)
        return outputs
