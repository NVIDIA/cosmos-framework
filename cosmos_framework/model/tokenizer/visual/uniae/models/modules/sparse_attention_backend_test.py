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

from __future__ import annotations

import pytest
import torch

from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention import full_attn
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks import (
    SparseTransformerBlock,
)

pytestmark = [pytest.mark.L0]


def _make_sparse_queries() -> SparseTensor:
    coords = torch.tensor(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [1, 0, 0, 0, 0],
        ],
        dtype=torch.int32,
    )
    feats = torch.randn(3, 2, 4)
    return SparseTensor(feats=feats, coords=coords)


def test_tensor_varlen_attention_routes_through_imaginaire_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_attention(
        *,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cumulative_seqlen_Q: torch.Tensor,
        cumulative_seqlen_KV: torch.Tensor,
        max_seqlen_Q: int,
        max_seqlen_KV: int,
        **kwargs: object,
    ) -> torch.Tensor:
        captured["query_shape"] = tuple(query.shape)
        captured["key_shape"] = tuple(key.shape)
        captured["value_shape"] = tuple(value.shape)
        captured["cu_q"] = cumulative_seqlen_Q.clone()
        captured["cu_kv"] = cumulative_seqlen_KV.clone()
        captured["max_q"] = max_seqlen_Q
        captured["max_kv"] = max_seqlen_KV
        captured["kwargs"] = kwargs
        return query + 1.0

    monkeypatch.setattr(full_attn, "i4_attention", _fake_attention)

    q = torch.randn(3, 2, 4)
    k = torch.randn(5, 2, 4)
    v = torch.randn(5, 2, 4)
    cu_q = torch.tensor([0, 2, 3], dtype=torch.int32)
    cu_kv = torch.tensor([0, 3, 5], dtype=torch.int32)

    out = full_attn.tensor_varlen_scaled_dot_product_attention(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_kv,
        max_q_seqlen=2,
        max_kv_seqlen=3,
    )

    assert out.shape == q.shape
    assert torch.allclose(out, q + 1.0)
    assert captured["query_shape"] == (1, 3, 2, 4)
    assert captured["key_shape"] == (1, 5, 2, 4)
    assert captured["value_shape"] == (1, 5, 2, 4)
    assert torch.equal(captured["cu_q"], cu_q)
    assert torch.equal(captured["cu_kv"], cu_kv)
    assert captured["max_q"] == 2
    assert captured["max_kv"] == 3
    assert captured["kwargs"] == {}


def test_tensor_dense_attention_routes_through_imaginaire_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_attention(
        *,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cumulative_seqlen_Q: torch.Tensor | None = None,
        cumulative_seqlen_KV: torch.Tensor | None = None,
        max_seqlen_Q: int | None = None,
        max_seqlen_KV: int | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        captured["query_shape"] = tuple(query.shape)
        captured["key_shape"] = tuple(key.shape)
        captured["value_shape"] = tuple(value.shape)
        # ignore cumulative_seqlen_Q, cumulative_seqlen_KV, max_seqlen_Q, max_seqlen_KV
        del cumulative_seqlen_Q, cumulative_seqlen_KV, max_seqlen_Q, max_seqlen_KV
        captured["kwargs"] = kwargs
        return query + 2.0

    monkeypatch.setattr(full_attn, "i4_attention", _fake_attention)

    q = torch.randn(2, 3, 2, 4)
    k = torch.randn(2, 3, 2, 4)
    v = torch.randn(2, 3, 2, 4)

    out = full_attn.tensor_dense_scaled_dot_product_attention(q=q, k=k, v=v)

    assert out.shape == q.shape
    assert torch.allclose(out, q + 2.0)
    assert captured["query_shape"] == (2, 3, 2, 4)
    assert captured["key_shape"] == (2, 3, 2, 4)
    assert captured["value_shape"] == (2, 3, 2, 4)
    assert captured["kwargs"] == {}


def test_sparse_attention_uses_sparse_and_override_sequence_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_attention(
        *,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cumulative_seqlen_Q: torch.Tensor,
        cumulative_seqlen_KV: torch.Tensor,
        max_seqlen_Q: int,
        max_seqlen_KV: int,
        **kwargs: object,
    ) -> torch.Tensor:
        captured["cu_q"] = cumulative_seqlen_Q.clone()
        captured["cu_kv"] = cumulative_seqlen_KV.clone()
        captured["max_q"] = max_seqlen_Q
        captured["max_kv"] = max_seqlen_KV
        captured["kwargs"] = kwargs
        return query

    monkeypatch.setattr(full_attn, "i4_attention", _fake_attention)

    q = _make_sparse_queries()
    k = torch.randn(3, 2, 4)
    v = torch.randn(3, 2, 4)
    cu_kv = torch.tensor([0, 1, 3], dtype=torch.int32)

    out = full_attn.sparse_scaled_dot_product_attention(
        q,
        k,
        v,
        kv_seqlen=[1, 2],
        cu_seqlens_kv=cu_kv,
        max_kv_seqlen=2,
    )

    assert isinstance(out, SparseTensor)
    assert out.coords.data_ptr() == q.coords.data_ptr()
    assert torch.equal(captured["cu_q"], torch.tensor([0, 2, 3], dtype=torch.int32))
    assert torch.equal(captured["cu_kv"], cu_kv)
    assert captured["max_q"] == 2
    assert captured["max_kv"] == 2
    assert captured["kwargs"] == {}


def test_sparse_transformer_block_rejects_non_full_modes() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'attn_mode'"):
        SparseTransformerBlock(
            channels=8,
            num_heads=1,
            attn_mode="windowed",
        )
