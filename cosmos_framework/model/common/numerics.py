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

"""Preserve eager reductions and rounding inside compiled inference blocks."""

import torch


# Not the legacy namespace ``cosmos_numerics``: legacy ``models.utils.numerics`` registers the same op there, and
# ``torch.library.custom_op`` silently destroys an earlier registration of the same name, which leaves the tree
# imported first with a dead op handle whenever one process imports both trees (RF-056 finding F-1).
@torch.library.custom_op("cosmos3_numerics::native_rms_norm", mutates_args=())
def native_rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    if torch.is_grad_enabled() and (hidden_states.requires_grad or weight.requires_grad):
        raise RuntimeError("Native RMSNorm is inference-only; disable autograd")
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + epsilon)
    return weight * hidden_states.to(input_dtype)


@native_rms_norm.register_fake
def _native_rms_norm_fake(hidden_states: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    return torch.empty_like(hidden_states, dtype=torch.promote_types(hidden_states.dtype, weight.dtype))
