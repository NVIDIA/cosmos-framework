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

"""Swap a training checkpoint's EMA weights into an already-built network.

A training checkpoint carries both weight sets: the live optimizer weights
under ``model.network.*`` and the EMA copies under ``model.ema.*``. The shared
loader in ``checkpoint.py`` keeps the live weights and drops the EMA buffers,
which is the right default for a published artifact but leaves the EMA weights
unscorable. This module fills that gap so one checkpoint can be benchmarked
both ways.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from loguru import logger

from cosmos_framework.checkpoint.tokenizer_lidar import load_artifact

# ``EMAModelTracker`` registers the EMA copies as buffers on the training
# model's ``ema`` submodule, so they land under this prefix in the saved state.
EMA_STATE_PREFIX = "ema."
# The tracker walks the *training* model's parameters, whose network sits at
# ``network.*``, so every buffer name carries that prefix too.
TRAINING_NETWORK_PREFIX = "network."


@dataclass(frozen=True)
class EmaLoadReport:
    """How completely a checkpoint's EMA weights covered the network."""

    applied: int
    parameters: int

    @property
    def skipped(self) -> int:
        """Parameters left on their live values for want of an EMA buffer."""
        return self.parameters - self.applied


def ema_state_key(parameter_name: str) -> str:
    """State-dict key holding the EMA copy of one network parameter.

    ``register_buffer`` rejects dots, so the tracker replaces every ``.`` in the
    parameter name with ``-``. Mapping forward from the parameter name is what
    keeps this unambiguous: parsing the dashes back into dots cannot tell a
    separator from a dash that was already part of a module's name.
    """
    return EMA_STATE_PREFIX + f"{TRAINING_NETWORK_PREFIX}{parameter_name}".replace(".", "-")


def apply_ema_weights(
    network: torch.nn.Module,
    checkpoint_path: str,
    *,
    backend_args: dict[str, object] | None = None,
) -> EmaLoadReport:
    """Overwrite ``network``'s parameters in place with the checkpoint's EMA copies.

    The network keeps its live values wherever the checkpoint holds no EMA
    buffer, which is what the tracker's own ``copy_to`` does: it only ever
    tracked the parameters that required gradients, so a frozen or
    non-trainable tensor legitimately has no EMA counterpart.

    An EMA buffer that matches no parameter is the reverse case and raises,
    since it means the architecture in hand is not the one that was trained and
    the scored weights would be a silent mixture of the two sets.
    """
    payload = load_artifact(checkpoint_path, backend_args=backend_args)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Checkpoint must be a mapping, got {type(payload).__name__}")
    state = payload.get("model", payload)
    if not isinstance(state, Mapping):
        raise TypeError(f"Checkpoint model state must be a mapping, got {type(state).__name__}")

    available = {
        key for key, value in state.items() if key.startswith(EMA_STATE_PREFIX) and isinstance(value, torch.Tensor)
    }
    if not available:
        raise ValueError(
            f"{checkpoint_path} carries no {EMA_STATE_PREFIX!r} buffers; it was trained without EMA "
            "and can only be scored on its live weights"
        )

    consumed: set[str] = set()
    parameters = 0
    with torch.no_grad():
        for name, parameter in network.named_parameters():
            parameters += 1
            key = ema_state_key(name)
            tensor = state.get(key)
            if tensor is None:
                continue
            if tuple(tensor.shape) != tuple(parameter.shape):
                raise ValueError(
                    f"{checkpoint_path}: EMA buffer {key!r} has shape {tuple(tensor.shape)}, "
                    f"but parameter {name!r} has shape {tuple(parameter.shape)}"
                )
            parameter.copy_(tensor.to(device=parameter.device, dtype=parameter.dtype))
            consumed.add(key)

    unmatched = sorted(available - consumed)
    if unmatched:
        preview = unmatched[:5]
        raise ValueError(
            f"{checkpoint_path}: {len(unmatched)} EMA buffers match no parameter of this network, "
            f"e.g. {preview}. The architecture does not match the one that was trained."
        )

    report = EmaLoadReport(applied=len(consumed), parameters=parameters)
    logger.info(
        "Applied {} EMA buffers to {} parameters from {} ({} left on live weights)",
        report.applied,
        report.parameters,
        checkpoint_path,
        report.skipped,
    )
    return report
