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

"""Tests for the ``cosmos`` HF attention adapter's argument routing.

``imaginaire.attention`` is stubbed out throughout: these cover the translation from HF's
attention protocol to imaginaire's signature, not the kernels (which need a GPU).
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn as nn

from cosmos_framework.model.attention import hf_attention_cosmos as adapter_module
from cosmos_framework.model.attention.hf_attention_cosmos import hf_attention_cosmos

NUM_HEADS = 2
HEAD_DIM = 4
SEQ_LENS = (3, 5)


class _RecordingAttention:
    """Stands in for ``imaginaire.attention.attention``, recording how it was called."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        self.calls.append({"query": query, "key": key, "value": value, **kwargs})
        return torch.zeros_like(query)  # [B,S,H,D], the BSHD layout the adapter returns as-is


@pytest.fixture
def recording_attention(monkeypatch: pytest.MonkeyPatch) -> _RecordingAttention:
    recorder = _RecordingAttention()
    monkeypatch.setattr(adapter_module, "imag_attention", recorder)
    return recorder


def _qkv() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sequence-packed BHSD operands, the layout HF hands the adapter."""
    shape = (1, NUM_HEADS, sum(SEQ_LENS), HEAD_DIM)
    return torch.randn(shape), torch.randn(shape), torch.randn(shape)


def _cu_seqlens(dtype: torch.dtype = torch.int32) -> torch.Tensor:
    return torch.tensor([0, SEQ_LENS[0], sum(SEQ_LENS)], dtype=dtype)  # [num_sequences+1]


@pytest.mark.L0
@pytest.mark.CPU
def test_varlen_kwargs_are_routed_to_imaginaire(recording_attention: _RecordingAttention) -> None:
    """HF's cu_seq_lens/max_length pair arrives as imaginaire's cumulative_seqlen/max_seqlen."""
    query, key, value = _qkv()
    cu_seqlens = _cu_seqlens()

    hf_attention_cosmos(
        nn.Identity(),
        query,
        key,
        value,
        attention_mask=None,
        cu_seq_lens_q=cu_seqlens,
        cu_seq_lens_k=cu_seqlens,
        max_length_q=max(SEQ_LENS),
        max_length_k=max(SEQ_LENS),
    )

    (call,) = recording_attention.calls
    assert torch.equal(call["cumulative_seqlen_Q"], cu_seqlens)
    assert torch.equal(call["cumulative_seqlen_KV"], cu_seqlens)
    assert call["max_seqlen_Q"] == max(SEQ_LENS)
    assert call["max_seqlen_KV"] == max(SEQ_LENS)


@pytest.mark.L0
@pytest.mark.CPU
def test_non_varlen_call_leaves_the_varlen_parameters_unset(recording_attention: _RecordingAttention) -> None:
    """Callers that pass no sequence lengths get dense attention, not an empty varlen batch."""
    query, key, value = _qkv()

    hf_attention_cosmos(nn.Identity(), query, key, value, attention_mask=None)

    (call,) = recording_attention.calls
    assert call["cumulative_seqlen_Q"] is None
    assert call["cumulative_seqlen_KV"] is None
    assert call["max_seqlen_Q"] is None
    assert call["max_seqlen_KV"] is None


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("legacy_key", ["cu_seqlens", "max_seqlen"])
def test_legacy_varlen_aliases_are_rejected(recording_attention: _RecordingAttention, legacy_key: str) -> None:
    query, key, value = _qkv()

    with pytest.raises(ValueError, match=legacy_key):
        hf_attention_cosmos(nn.Identity(), query, key, value, attention_mask=None, **{legacy_key: 1})
    assert not recording_attention.calls


@pytest.mark.L0
@pytest.mark.CPU
def test_attention_adapter_compiles_without_legacy_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dynamo must trace the normal path through the legacy-kwargs guard."""

    def fake_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return query + key + value

    monkeypatch.setattr(adapter_module, "imag_attention", fake_attention)
    query = torch.ones(1, NUM_HEADS, sum(SEQ_LENS), HEAD_DIM, dtype=torch.bfloat16)
    compiled = torch.compile(adapter_module._hf_attention_cosmos_local, backend="eager", fullgraph=True)

    output, weights = compiled(nn.Identity(), query, query, query, attention_mask=None)

    assert output.shape == (1, sum(SEQ_LENS), NUM_HEADS, HEAD_DIM)
    assert weights is None


@pytest.mark.L0
@pytest.mark.CPU
def test_compiled_cp_attention_uses_dtensor_exchange(
    recording_attention: _RecordingAttention, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A compiled CP decoder must never enter the eager custom-autograd exchange."""
    module = nn.Identity()
    module.is_causal = True
    module._cosmos_cp_group = object()
    module._cosmos_cp_mesh = object()
    exchanges: list[tuple[torch.Size, int, int]] = []

    def record_exchange(
        tensor: torch.Tensor, mesh: object, *, scatter_dim: int, gather_dim: int
    ) -> torch.Tensor:  # tensor: [B,H,T,D] or [B,T,H,D], returns same shape in this routing test
        assert mesh is module._cosmos_cp_mesh
        exchanges.append((tensor.shape, scatter_dim, gather_dim))
        return tensor  # [B,H,T,D] or [B,T,H,D]

    def reject_eager_exchange(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise AssertionError("compiled CP called the eager exchange")

    monkeypatch.setattr(adapter_module, "sequence_all_to_all_dtensor", record_exchange)
    monkeypatch.setattr(adapter_module, "sequence_all_to_all", reject_eager_exchange)
    query, key, value = _qkv()
    hf_attention_cosmos(module, query, key, value, attention_mask=None)

    assert len(recording_attention.calls) == 1
    assert exchanges == [
        (query.shape, 1, 2),
        (key.shape, 1, 2),
        (value.shape, 1, 2),
        (torch.Size((1, sum(SEQ_LENS), NUM_HEADS, HEAD_DIM)), 1, 2),
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_int64_cu_seqlens_are_cast_to_the_int32_imaginaire_requires(
    recording_attention: _RecordingAttention,
) -> None:
    query, key, value = _qkv()
    cu_seqlens = _cu_seqlens(dtype=torch.int64)

    hf_attention_cosmos(
        nn.Identity(),
        query,
        key,
        value,
        attention_mask=None,
        cu_seq_lens_q=cu_seqlens,
        cu_seq_lens_k=cu_seqlens,
        max_length_q=max(SEQ_LENS),
        max_length_k=max(SEQ_LENS),
    )

    (call,) = recording_attention.calls
    assert call["cumulative_seqlen_Q"].dtype == torch.int32
    assert call["cumulative_seqlen_KV"].dtype == torch.int32


@pytest.mark.L0
@pytest.mark.CPU
def test_tensor_max_length_is_rejected_rather_than_synced(recording_attention: _RecordingAttention) -> None:
    """HF's own call sites pass a tensor max; accepting it would cost a sync per call."""
    query, key, value = _qkv()
    cu_seqlens = _cu_seqlens()
    max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()  # what HF's flash_attention_2 branch builds

    with pytest.raises(TypeError, match="must be Python ints"):
        hf_attention_cosmos(
            nn.Identity(),
            query,
            key,
            value,
            attention_mask=None,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=max_seqlen,
            max_length_k=max_seqlen,
        )
    assert not recording_attention.calls


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"cu_seq_lens_q": _cu_seqlens()}, "both cu_seq_lens_q and cu_seq_lens_k"),
        (
            {"cu_seq_lens_q": _cu_seqlens(), "cu_seq_lens_k": _cu_seqlens(), "max_length_q": max(SEQ_LENS)},
            "both max_length_q and max_length_k",
        ),
    ],
    ids=["half_cu_seqlens", "half_max_lengths"],
)
def test_partial_varlen_arguments_are_rejected(
    recording_attention: _RecordingAttention, kwargs: dict[str, Any], match: str
) -> None:
    query, key, value = _qkv()

    with pytest.raises(ValueError, match=match):
        hf_attention_cosmos(nn.Identity(), query, key, value, attention_mask=None, **kwargs)
    assert not recording_attention.calls
