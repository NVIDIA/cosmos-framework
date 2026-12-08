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

"""Parallelisation utilities for LLM-backed models (mirrors parallelize_unified_mot.py)."""

from typing import Callable

import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper as ptd_checkpoint_wrapper,
)
from torch.distributed.fsdp import fully_shard

from cosmos_framework.configs.base.defaults.experimental.llm import LLMParallelismConfig
from cosmos_framework.parallelism.mesh import ParallelDims


def _get_no_split_module_names(model: nn.Module) -> set[str]:
    raw_no_split_modules = getattr(model, "_no_split_modules", None)
    if raw_no_split_modules is None:
        raise ValueError(
            f"{type(model).__name__} must define _no_split_modules so apply_fsdp can discover shardable blocks."
        )
    if isinstance(raw_no_split_modules, str):
        raise TypeError(f"{type(model).__name__}._no_split_modules must be a sequence of class names, not a string.")

    no_split_names: set[str] = set()
    for module_name in raw_no_split_modules:
        if not isinstance(module_name, str):
            raise TypeError(
                f"{type(model).__name__}._no_split_modules entries must be strings, got {type(module_name).__name__}."
            )
        no_split_names.add(module_name)

    if not no_split_names:
        raise ValueError(f"{type(model).__name__}._no_split_modules must include at least one block class name.")
    return no_split_names


def _get_fsdp_blocks(model: nn.Module) -> list[nn.Module]:
    no_split_names = _get_no_split_module_names(model)
    blocks = [
        module
        for module in reversed(list(model.modules()))
        if module is not model and type(module).__name__ in no_split_names
    ]
    if not blocks:
        raise ValueError(
            f"{type(model).__name__}._no_split_modules={sorted(no_split_names)} did not match any submodules."
        )
    return blocks


def apply_ac(model: nn.Module, get_transformer_layers: Callable[[nn.Module], nn.ModuleList]) -> None:
    """Apply activation checkpointing to each transformer block."""
    layers = get_transformer_layers(model)
    for layer_id, block in layers.named_children():
        block = ptd_checkpoint_wrapper(block, preserve_rng_state=True)
        layers.register_module(layer_id, block)


def apply_compile(
    model: nn.Module, get_transformer_layers: Callable[[nn.Module], nn.ModuleList], config: LLMParallelismConfig
) -> None:
    """Apply torch.compile to each transformer block."""
    layers = get_transformer_layers(model)
    for layer_id, block in layers.named_children():
        block = torch.compile(block, fullgraph=True)
        layers.register_module(layer_id, block)


def apply_fsdp(
    model: nn.Module,
    parallel_dims: ParallelDims,
) -> None:
    """Apply FSDP2 data parallelism: shard HF no-split blocks, then the root model."""
    for block in _get_fsdp_blocks(model):
        fully_shard(block, mesh=parallel_dims.dp_mesh)
    fully_shard(model, mesh=parallel_dims.dp_mesh)


def parallelize_llm(
    model: nn.Module,
    get_transformer_layers: Callable[[nn.Module], nn.ModuleList],
    parallel_dims: ParallelDims | None,
    config: LLMParallelismConfig,
) -> nn.Module:
    """Optimize the LLM using activation checkpointing, torch.compile, and FSDP.

    Follows the same pattern as ``parallelize_unified_mot`` but adapted for
    HuggingFace-style LLM/DiT modules:

    1. Activation checkpointing (per-layer PTD wrapper).
    2. Per-layer ``torch.compile``.
    3. FSDP2 sharding (per-block + root model) when ``parallel_dims`` enables
       ``dp_shard > 1``.

    This is called before ``to_empty``. For the normal random-init path, FSDP2
    also runs here on the meta model so materialization only allocates sharded
    parameter storage.
    """
    if config.use_activation_checkpointing:
        apply_ac(model, get_transformer_layers)
    if config.use_torch_compile:
        apply_compile(model, get_transformer_layers, config)
    if parallel_dims is not None and parallel_dims.dp_shard_enabled:
        apply_fsdp(model, parallel_dims)
    return model
