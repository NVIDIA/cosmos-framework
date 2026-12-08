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

"""Deterministic encoder-and-decoder APE zeroing for the promoted Unified U0."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

ENCODER_PE_REGULAR_KEY = "network.encoder.pos_embedder.position_embedding.weight"
ENCODER_PE_EMA_KEY = "ema.network-encoder-pos_embedder-position_embedding-weight"
DECODER_PE_REGULAR_KEY = "network.decoder.pos_embedder.position_embedding.weight"
DECODER_PE_EMA_KEY = "ema.network-decoder-pos_embedder-position_embedding-weight"


@dataclass(frozen=True)
class EncoderDecoderAPEZeroingReport:
    """Exact learned-APE tensors and schema changed by the production transform."""

    encoder_regular_key: str
    encoder_ema_key: str
    decoder_regular_key: str
    decoder_ema_key: str
    entry_count: int
    channel_count: int
    reduction: str


def _validate_synchronized_ape_pair(
    model_state: Mapping[str, Any],
    *,
    regular_key: str,
    ema_key: str,
    component: str,
) -> tuple[torch.Tensor, torch.Tensor]:  # returns regular: [H*W,C], ema: [H*W,C]
    """Return one shape-valid, floating-point, synchronized regular/EMA APE pair."""
    regular_weight = model_state.get(regular_key)  # [H*W,C]
    ema_weight = model_state.get(ema_key)  # [H*W,C]
    if not isinstance(regular_weight, torch.Tensor):
        raise KeyError(f"Unified U0 model state lacks tensor {regular_key!r}.")
    if not isinstance(ema_weight, torch.Tensor):
        raise KeyError(f"Unified U0 model state lacks tensor {ema_key!r}.")
    if regular_weight.ndim != 2:
        raise ValueError(f"Unified {component} learned APE must have shape [H*W,C], got {tuple(regular_weight.shape)}.")
    if regular_weight.shape != ema_weight.shape:
        raise ValueError(
            f"Unified {component} learned-APE regular and EMA shapes differ: "
            f"regular={tuple(regular_weight.shape)}, ema={tuple(ema_weight.shape)}."
        )
    if not regular_weight.is_floating_point() or not ema_weight.is_floating_point():
        raise TypeError(f"Unified {component} learned-APE regular and EMA tensors must be floating point.")
    regular_as_ema = regular_weight.detach().to(dtype=ema_weight.dtype)  # [H*W,C]
    if not torch.equal(regular_as_ema, ema_weight.detach()):
        raise ValueError(f"Unified U0 {component} learned-PE regular and EMA values are not exactly synchronized.")
    return regular_weight, ema_weight


def zero_unified_encoder_decoder_ape_state(
    model_state: Mapping[str, Any],
) -> tuple[dict[str, Any], EncoderDecoderAPEZeroingReport]:
    """Return a shallow state copy with exactly both learned APE tables and their EMA copies zeroed."""
    encoder_regular, encoder_ema = _validate_synchronized_ape_pair(
        model_state,
        regular_key=ENCODER_PE_REGULAR_KEY,
        ema_key=ENCODER_PE_EMA_KEY,
        component="encoder",
    )
    decoder_regular, decoder_ema = _validate_synchronized_ape_pair(
        model_state,
        regular_key=DECODER_PE_REGULAR_KEY,
        ema_key=DECODER_PE_EMA_KEY,
        component="decoder",
    )
    if encoder_regular.shape != decoder_regular.shape:
        raise ValueError(
            "Unified encoder and decoder learned-APE schemas differ: "
            f"encoder={tuple(encoder_regular.shape)}, decoder={tuple(decoder_regular.shape)}."
        )

    transformed_state = dict(model_state)
    transformed_state[ENCODER_PE_REGULAR_KEY] = torch.zeros_like(encoder_regular)  # [H*W,C]
    transformed_state[ENCODER_PE_EMA_KEY] = torch.zeros_like(encoder_ema)  # [H*W,C]
    transformed_state[DECODER_PE_REGULAR_KEY] = torch.zeros_like(decoder_regular)  # [H*W,C]
    transformed_state[DECODER_PE_EMA_KEY] = torch.zeros_like(decoder_ema)  # [H*W,C]
    report = EncoderDecoderAPEZeroingReport(
        encoder_regular_key=ENCODER_PE_REGULAR_KEY,
        encoder_ema_key=ENCODER_PE_EMA_KEY,
        decoder_regular_key=DECODER_PE_REGULAR_KEY,
        decoder_ema_key=DECODER_PE_EMA_KEY,
        entry_count=encoder_regular.shape[0],
        channel_count=encoder_regular.shape[1],
        reduction="fill_complete_encoder_and_decoder_learned_position_tables_with_zero",
    )
    return transformed_state, report
