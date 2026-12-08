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

"""Tests for ``ReasonerKVCache``."""

import torch

from cosmos_framework.inference.optimization.cache import ReasonerKVCache

# -----------------------------------------------------------------------------
# ReasonerKVCache
# -----------------------------------------------------------------------------


def _kv(batch: int, seqlen: int, num_kv_heads: int = 2, head_dim: int = 4) -> torch.Tensor:
    """Build a deterministic [B, T, num_kv_heads, head_dim] tensor."""
    n = batch * seqlen * num_kv_heads * head_dim
    return torch.arange(n, dtype=torch.float32).reshape(batch, seqlen, num_kv_heads, head_dim)


def test_reasoner_kv_cache_empty() -> None:
    cache = ReasonerKVCache.empty(num_layers=3)
    assert cache.num_layers == 3
    assert cache.keys == [None, None, None]
    assert cache.values == [None, None, None]
    # seq_len is 0 while the first layer is unpopulated.
    assert cache.seq_len == 0


def test_reasoner_kv_cache_update_populates_then_appends() -> None:
    cache = ReasonerKVCache.empty(num_layers=2)

    k0 = _kv(batch=1, seqlen=3)
    v0 = _kv(batch=1, seqlen=3) + 100.0
    out_k, out_v = cache.update(layer_idx=0, k=k0, v=v0)

    # First update populates the layer verbatim and returns the stored tensors.
    assert out_k is cache.keys[0]
    assert out_v is cache.values[0]
    torch.testing.assert_close(out_k, k0)
    torch.testing.assert_close(out_v, v0)
    assert cache.seq_len == 3

    # Second update concatenates along the sequence dim (dim=1).
    k1 = _kv(batch=1, seqlen=2) + 1000.0
    v1 = _kv(batch=1, seqlen=2) + 2000.0
    out_k, out_v = cache.update(layer_idx=0, k=k1, v=v1)
    assert out_k.shape[1] == 5
    assert out_v.shape[1] == 5
    torch.testing.assert_close(out_k, torch.cat([k0, k1], dim=1))
    torch.testing.assert_close(out_v, torch.cat([v0, v1], dim=1))
    assert cache.seq_len == 5

    # Other layers remain untouched by updates to layer 0.
    assert cache.keys[1] is None


def test_reasoner_kv_cache_reset() -> None:
    cache = ReasonerKVCache.empty(num_layers=2)
    cache.update(layer_idx=0, k=_kv(1, 3), v=_kv(1, 3))
    cache.update(layer_idx=1, k=_kv(1, 3), v=_kv(1, 3))
    assert cache.seq_len == 3

    cache.reset()
    assert cache.keys == [None, None]
    assert cache.values == [None, None]
    assert cache.seq_len == 0
