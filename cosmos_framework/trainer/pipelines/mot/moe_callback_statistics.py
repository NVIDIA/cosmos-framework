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

"""Preserve the MoE callback-window statistics across a forward that must not count as training.

Torch-only on purpose: it names the buffers instead of importing the Qwen3-VL MoE module, whose
import loads the routed-expert kernels.
"""

from collections.abc import Iterable

import torch

# Callback-window accumulators updated by Qwen3VLMoeTextSparseMoeBlock.forward
# even in eval mode. Limit restoration to this training state: derived model
# caches such as rotary inv_freq must stay consistent with their cache metadata.
MOE_CALLBACK_STATISTICS: frozenset[str] = frozenset(
    {
        "total_tokens_per_expert",
        "total_tokens",
        "stability_tokens_per_expert",
        "stability_total_tokens",
        "sum_token_entropy",
        "sum_per_token_soft_eff",
        "sum_router_prob_per_expert",
        "coactivation_counts",
    }
)

# (module, buffer name, the registered buffer object, its clone at snapshot time); either tensor may be None.
MoECallbackStatisticsSnapshot = list[tuple[torch.nn.Module, str, torch.Tensor | None, torch.Tensor | None]]


def snapshot_moe_callback_statistics(modules: Iterable[torch.nn.Module]) -> MoECallbackStatisticsSnapshot:
    """Clone each module's nonpersistent callback-statistics buffers, keeping the registered objects.

    ``modules`` is walked as given; pass each module once.
    """
    buffers: MoECallbackStatisticsSnapshot = []
    for module in modules:
        for name in module._non_persistent_buffers_set & MOE_CALLBACK_STATISTICS:
            value = module._buffers[name]
            buffers.append((module, name, value, None if value is None else value.clone()))
    return buffers


def restore_moe_callback_statistics(buffers: MoECallbackStatisticsSnapshot) -> None:
    """Copy the snapshot values back into the original buffer objects and re-register those objects."""
    with torch.no_grad():
        for module, name, original, saved in buffers:
            if original is not None:
                original.copy_(saved)
            module._buffers[name] = original
