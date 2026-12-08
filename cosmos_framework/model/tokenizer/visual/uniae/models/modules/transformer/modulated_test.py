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

"""Tests for modulated sparse transformer blocks."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _make_sparse_tensor() -> SparseTensor:
    coords = torch.tensor(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 1, 0],
        ],
        dtype=torch.int32,
    )
    feats = torch.randn(coords.shape[0], 8)
    return SparseTensor(feats, coords)


class _FakeAttention(nn.Module):
    instances: list["_FakeAttention"] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__()
        del args
        self.init_kwargs = dict(kwargs)
        self.calls: list[dict[str, object]] = []
        _FakeAttention.instances.append(self)

    def forward(
        self,
        x: SparseTensor,
        context: SparseTensor | torch.Tensor | None = None,
        kv_cache: dict[str, SparseTensor] | None = None,
        kv_cache_size: int | None = None,
    ) -> tuple[SparseTensor, dict[str, SparseTensor]]:
        del kv_cache, kv_cache_size
        self.calls.append({"context": context})
        delta = 2.0 if context is not None else 1.0
        return x.replace(x.feats + delta), {}


def test_modulated_sparse_transformer_block_uses_current_attention_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.modulated as modulated

    _FakeAttention.instances.clear()
    monkeypatch.setattr(
        "cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules.SparseMultiHeadAttention",
        _FakeAttention,
    )

    block = modulated.ModulatedSparseTransformerBlock(
        channels=8,
        num_heads=2,
        qkv_bias=True,
        use_rope=True,
        pos_cls_token=7,
    )

    assert len(_FakeAttention.instances) == 1
    assert _FakeAttention.instances[0].init_kwargs["use_bias"] is True
    assert _FakeAttention.instances[0].init_kwargs["pos_cls_token"] == 7

    x = _make_sparse_tensor()
    mod = torch.zeros(x.feats.shape[0], 8)
    out = block(x, mod)

    assert isinstance(out, SparseTensor)
    assert out.feats.shape == x.feats.shape
    assert len(_FakeAttention.instances[0].calls) == 1


def test_modulated_sparse_transformer_cross_block_unpacks_attention_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.modulated as modulated

    _FakeAttention.instances.clear()
    monkeypatch.setattr(
        "cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules.SparseMultiHeadAttention",
        _FakeAttention,
    )

    block = modulated.ModulatedSparseTransformerCrossBlock(
        channels=8,
        ctx_channels=8,
        num_heads=2,
        qkv_bias=False,
        use_rope=True,
    )

    assert len(_FakeAttention.instances) == 2
    assert _FakeAttention.instances[0].init_kwargs["use_bias"] is False
    assert _FakeAttention.instances[1].init_kwargs["use_bias"] is False

    x = _make_sparse_tensor()
    mod = torch.zeros(x.feats.shape[0], 8)
    out = block(x, mod, context=x)

    assert isinstance(out, SparseTensor)
    assert out.feats.shape == x.feats.shape
    assert _FakeAttention.instances[0].calls[0]["context"] is None
    assert _FakeAttention.instances[1].calls[0]["context"] is x
