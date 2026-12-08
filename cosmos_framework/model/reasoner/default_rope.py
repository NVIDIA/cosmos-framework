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

"""Default (unscaled) RoPE for the vendored reasoner text models, without touching Transformers' registry.

Transformers 5 removed ``"default"`` from ``ROPE_INIT_FUNCTIONS``: each stock model computes its default RoPE
with its own ``compute_default_rope_parameters``. The vendored modules still use the Transformers 4 formula.
Writing it into the process-global registry would make stock Transformers 5 models built later in the same
process (their configs keep ``rope_theta`` in ``rope_parameters``) pick it up and fail, so the vendored rotary
embeddings resolve it locally instead.

Code outside the framework that reads ``ROPE_INIT_FUNCTIONS["default"]`` while it is constructed gets the entry
for the length of ``default_rope_in_registry`` only.
"""

import contextlib
from collections.abc import Callable, Iterator
from typing import Any

import torch
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


def compute_default_rope_parameters(
    config: Any, device: torch.device | None = None, **kwargs: Any
) -> tuple[torch.Tensor, float]:  # -> ([dim//2], attention_factor)
    """Transformers 4.57's ``_compute_default_rope_parameters``, op for op."""
    base = config.rope_theta
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
    )  # [dim//2]
    return inv_freq, 1.0


def resolve_rope_init_fn(rope_type: str) -> Callable[..., tuple[torch.Tensor, float]]:
    """The registry initializer for ``rope_type``, or the default above when the registry has no ``"default"``.

    Transformers 4 keeps its own ``"default"`` entry, which this returns unchanged.
    """
    if rope_type == "default" and rope_type not in ROPE_INIT_FUNCTIONS:
        return compute_default_rope_parameters
    return ROPE_INIT_FUNCTIONS[rope_type]


@contextlib.contextmanager
def default_rope_in_registry() -> Iterator[None]:
    """Hold ``"default"`` in the registry inside the block; the registry is as it was afterwards.

    The ``diffusers_cosmos3`` transformer reads ``ROPE_INIT_FUNCTIONS["default"]`` in its constructor. The legacy
    reasoner module wrote that entry at import, for the whole process; here it lasts for the construction only.
    Transformers 4 has its own entry, which stays untouched.
    """
    if "default" in ROPE_INIT_FUNCTIONS:
        yield
        return
    ROPE_INIT_FUNCTIONS["default"] = compute_default_rope_parameters
    try:
        yield
    finally:
        del ROPE_INIT_FUNCTIONS["default"]
