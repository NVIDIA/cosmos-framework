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

"""Exact regular-network initialization for the sim-auto recipe."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, set_model_state_dict

from cosmos_framework.checkpoint.expert_layout import ExpertLayoutLoadPlanner
from cosmos_framework.checkpoint.interactive.storage_reader import get_storage_reader
from cosmos_framework.runtime.logging import log


def validate_regular_checkpoint(state: dict[str, Any], metadata: Any) -> None:
    """Reject regular tensors in the checkpoint that the model does not have.

    ``dcp.load`` with ``allow_partial_load=False`` rejects missing and differently shaped tensors, but
    silently skips checkpoint tensors the state dict does not ask for.
    """
    expected = {f"net.{key}" for key in state if not key.endswith("_extra_state")}
    unexpected = sorted(
        key
        for key in metadata.state_dict_metadata
        if key.startswith("net.") and not key.endswith("_extra_state") and key not in expected
    )
    if unexpected:
        raise ValueError(f"Sim-auto requires an exact regular checkpoint: unexpected={unexpected[:20]}")


def load_regular_checkpoint(
    net: torch.nn.Module,
    ckpt_path: str,
    prefix: str = "net",
    credential_path: str | None = None,
) -> None:
    """Load exact regular weights, rejecting missing, unexpected, or mismatched tensors."""
    if prefix != "net":
        raise ValueError("Sim-auto initializes exclusively from regular net weights, not EMA.")
    reader = get_storage_reader(ckpt_path, credential_path)
    state = get_model_state_dict(net)
    metadata = reader.read_metadata()
    validate_regular_checkpoint(state, metadata)
    loading = {f"net.{key}": value for key, value in state.items() if not key.endswith("_extra_state")}
    dcp.load(loading, storage_reader=reader, planner=ExpertLayoutLoadPlanner(allow_partial_load=False))
    restored = {key: loading.get(f"net.{key}", value) for key, value in state.items()}
    result = set_model_state_dict(net, restored, options=StateDictOptions(strict=True))
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(f"Sim-auto regular restore was not exact: {result}")
    log.info(f"[SimAuto] Exact regular restore: {len(loading)} keys from {ckpt_path}")
