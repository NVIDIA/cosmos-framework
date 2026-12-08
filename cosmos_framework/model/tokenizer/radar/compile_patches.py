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

"""``torch.compile`` of the memory-bound code around the radar tokenizer's attention kernels (opt-in).

The tokenizer training step is memory-bound: element-wise ops, casts and reductions take most of the GPU time, matmuls
about 5%. Compiling the code *around* the attention kernels fuses those ops. ``compile_network(network, parts)``
replaces, on the given network's own modules only, these methods by ``torch.compile``d versions of the *same* Python
code. Parameters, state-dict keys and the function are unchanged; only kernel fusion (and so the bf16 rounding of
intermediates) differs, so results are close to eager but not bitwise equal. The NATTEN and SDPA attention calls
stay eager, outside every compiled region.

Parts (``model.config.network.compile_parts``):

* ``norm``: ``RMSNorm.forward``.
* ``ffn``: ``FeedForwardNetwork.forward`` (RMSNorm, GEGLU, output projection, residual).
* ``attn``: the code before and after the neighbourhood-attention kernel of every
  ``CircularNeighborhoodSelfAttentionBlock`` (RMSNorm, QKV projection, q/k normalisation and scale, axial RoPE,
  circular pad; unpad, output projection, residual), and ``CausalTemporalAttention._project_qkv`` / ``_finish``
  around the temporal SDPA call.

Options:

* ``dynamic`` (``"auto"``): ``"auto"`` is torch's automatic dynamic shapes (a function seen at a second shape is
  recompiled once as a dynamic graph; this is what was benchmarked), ``"static"`` is one static graph per input shape
  (``torch.compile(dynamic=False)``), ``"dynamic"`` is dynamic from the first call.
* ``num_threads`` (``1``): set the calling (main) thread to 1 CPU intra-op thread; ``None`` leaves the count alone.
  Dynamo guards each compiled graph on ``torch.get_num_threads()``. The per-block checkpoint recompute runs in the
  autograd engine's device thread, and the DataLoader's pin-memory thread sets ``torch.set_num_threads(1)``, which
  threads created later inherit while the main thread keeps its own count. On torch >= 2.10 the recompute then misses
  the forward's cache entry, recompiles until it hits the recompile limit (dynamo config is thread-local there, so a
  raised limit does not reach that thread), falls back to eager and saves different tensors: ``CheckpointError`` at
  the first backward. Giving the main thread the same count as every other thread removes the mismatch. It only
  affects CPU ops of the training process; loader workers are separate processes and GPU kernels are unchanged.

The compiled functions are shared by every network in the process (one compile cache), and the dynamo cache limits
are raised because each function runs at every stage resolution of the encoder and decoder.
"""

from __future__ import annotations

import functools
import types
from collections.abc import Callable, Sequence
from typing import Any

import einops
import torch

from cosmos_framework.model.tokenizer.lidar.network import transformer_vae as tv

COMPILE_PARTS = ("norm", "ffn", "attn")
COMPILE_DYNAMIC = {"auto": None, "static": False, "dynamic": True}


def validate_compile_options(parts: Sequence[str] | None, dynamic: str, num_threads: int | None) -> tuple[str, ...]:
    """The validated, de-duplicated parts (in ``COMPILE_PARTS`` order); raises on unknown values."""
    if isinstance(parts, str):
        raise TypeError(f"compile_parts must be a list of part names, got the string {parts!r}")
    requested = tuple(parts or ())
    unknown = sorted(set(requested) - set(COMPILE_PARTS))
    if unknown:
        raise ValueError(f"unknown compile_parts {unknown}; expected a subset of {list(COMPILE_PARTS)}")
    if dynamic not in COMPILE_DYNAMIC:
        raise ValueError(f"compile_dynamic must be one of {sorted(COMPILE_DYNAMIC)}, got {dynamic!r}")
    if num_threads is not None and (isinstance(num_threads, bool) or num_threads != 1):
        # Another count would recreate the mismatch with the pin-memory thread's 1 that this option exists to remove.
        raise ValueError(f"compile_num_threads must be 1 or None, got {num_threads!r}")
    return tuple(part for part in COMPILE_PARTS if part in requested)


def _spatial_prep(self: Any, x: torch.Tensor, coords: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """``CircularNeighborhoodSelfAttentionBlock.residual`` up to the attention kernel."""
    h = self.norm(x)
    qkv = self.qkv_proj(h)
    q, k, v = einops.rearrange(qkv, "B H W (T N D) -> T B H W N D", T=3, D=self.head_dim)
    q, k = self.scale_qk(q, k)
    q, k = self.apply_rope_qk(q, k, coords)
    return self.before_attn(q, k, v)


def _spatial_post(self: Any, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """``CircularNeighborhoodSelfAttentionBlock.residual`` after the attention kernel, plus ``forward``'s residual."""
    h = einops.rearrange(h, "B H W N D -> B H W (N D)")
    h = self.after_attn(h)
    h = self.dropout(h)
    h = self.out_proj(h)
    return x + h


_SOURCES: dict[str, Callable[..., Any]] = {
    "norm": tv.RMSNorm.forward,
    "ffn": tv.FeedForwardNetwork.forward,
    "spatial_prep": _spatial_prep,
    "spatial_post": _spatial_post,
    "temporal_project_qkv": tv.CausalTemporalAttention._project_qkv,
    "temporal_finish": tv.CausalTemporalAttention._finish,
}


@functools.lru_cache(maxsize=None)
def _compiled(name: str, dynamic: str) -> Callable[..., Any]:
    """One compiled function per (source, dynamic mode) for the whole process."""
    flag = COMPILE_DYNAMIC[dynamic]
    return torch.compile(_SOURCES[name], **({} if flag is None else {"dynamic": flag}))


def _neighborhood_forward(self: Any, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """``CircularNeighborhoodSelfAttentionBlock.forward`` with the code around the NATTEN call compiled."""
    dynamic = self._radar_compile_dynamic
    q, k, v = _compiled("spatial_prep", dynamic)(self, x, coords)
    h = tv._natten_na2d()(query=q, key=k, value=v, kernel_size=self.kernel_size, dilation=self.dilation, scale=1.0)
    return _compiled("spatial_post", dynamic)(self, x, h)


def _configure_dynamo() -> None:
    import torch._dynamo

    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    torch._dynamo.config.accumulated_cache_size_limit = max(torch._dynamo.config.accumulated_cache_size_limit, 512)


def compile_network(
    network: torch.nn.Module, parts: Sequence[str], *, dynamic: str = "auto", num_threads: int | None = 1
) -> dict[str, int]:
    """Bind the compiled methods of ``parts`` onto ``network``'s modules; returns the number of modules per part.

    Only this network's module instances change (an instance attribute shadows the class method), so other models in
    the process, including the LiDAR tokenizer that shares these classes, keep their eager code. ``copy.deepcopy``
    rebinds the methods to the copy.
    """
    parts = validate_compile_options(parts, dynamic, num_threads)
    counts = dict.fromkeys(parts, 0)
    if not parts:
        return counts
    _configure_dynamo()
    if num_threads is not None:
        torch.set_num_threads(int(num_threads))
    for module in network.modules():
        if "norm" in parts and isinstance(module, tv.RMSNorm):
            module.forward = types.MethodType(_compiled("norm", dynamic), module)
            counts["norm"] += 1
        if "ffn" in parts and isinstance(module, tv.FeedForwardNetwork):
            module.forward = types.MethodType(_compiled("ffn", dynamic), module)
            counts["ffn"] += 1
        if "attn" in parts and isinstance(module, tv.CircularNeighborhoodSelfAttentionBlock):
            module._radar_compile_dynamic = dynamic
            module.forward = types.MethodType(_neighborhood_forward, module)
            counts["attn"] += 1
        if "attn" in parts and isinstance(module, tv.CausalTemporalAttention):
            module._project_qkv = types.MethodType(_compiled("temporal_project_qkv", dynamic), module)
            module._finish = types.MethodType(_compiled("temporal_finish", dynamic), module)
            counts["attn"] += 1
    return counts
