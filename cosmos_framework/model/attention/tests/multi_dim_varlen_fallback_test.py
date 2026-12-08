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

"""Tests for inference on NATTEN builds without native multi-dimensional varlen."""

import pytest
import torch
from torch import Tensor

import cosmos_framework.model.attention.frontend as frontend
import cosmos_framework.model.attention.natten as natten
from cosmos_framework.model.attention.varlen import (
    NATTEN_FIXED_MULTI_DIM_FALLBACK_KEY,
    generate_multi_dim_varlen_parameters,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_legacy_natten_metadata_fallback_is_inference_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(natten, "natten_supported", lambda: True)
    monkeypatch.setattr(natten, "natten_version_satisfies", lambda _minimum: False)

    metadata = generate_multi_dim_varlen_parameters(
        token_layout_list=[(2, 3), (2, 3)],
        head_dim=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
        requires_grad=False,
        is_causal=(True, False),
    )
    assert metadata[NATTEN_FIXED_MULTI_DIM_FALLBACK_KEY] is True
    assert metadata["token_layout_list"] == ((2, 3), (2, 3))

    with pytest.raises(RuntimeError, match="when gradients are enabled"):
        generate_multi_dim_varlen_parameters(
            token_layout_list=[(2, 3), (2, 3)],
            head_dim=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
            requires_grad=True,
            is_causal=(True, False),
        )


def test_fixed_multi_dim_fallback_batches_identical_layouts(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, ...]] = []

    def fake_multi_dimensional_attention(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        **_kwargs: object,
    ) -> tuple[Tensor, Tensor]:  # query: [B,*X,H,D], returns ([B,*X,H,D],[B,*X,H])
        del key, value
        calls.append(tuple(query.shape))
        lse = query.new_zeros(query.shape[:-1])  # [B,*X,H]
        return query, lse

    monkeypatch.setattr(frontend, "multi_dimensional_attention", fake_multi_dimensional_attention)
    query = torch.arange(12 * 2 * 4, dtype=torch.float32).reshape(1, 12, 2, 4)  # [1,S,H,D]
    key = query.clone()  # [1,S,H_KV,D]
    value = query.clone()  # [1,S,H_KV,D_V]
    metadata = {
        NATTEN_FIXED_MULTI_DIM_FALLBACK_KEY: True,
        "token_layout_list": ((2, 3), (2, 3)),
        "window_size_list": None,
        "stride_list": None,
        "dilation_list": None,
        "is_causal": (True, False),
    }

    output, lse = frontend.multi_dimensional_attention_varlen(
        query=query,
        key=key,
        value=value,
        metadata=metadata,
        backend="natten",
        return_lse=True,
    )

    assert calls == [(2, 2, 3, 2, 4)]
    torch.testing.assert_close(output, query)
    torch.testing.assert_close(lse, query.new_zeros((1, 12, 2)))


def test_fixed_multi_dim_fallback_preserves_heterogeneous_layout_order(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, ...]] = []

    def fake_multi_dimensional_attention(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        **_kwargs: object,
    ) -> tuple[Tensor, Tensor]:  # query: [1,*X,H,D], returns ([1,*X,H,D],[1,*X,H])
        del key, value
        calls.append(tuple(query.shape))
        lse = query.new_zeros(query.shape[:-1])  # [1,*X,H]
        return query, lse

    monkeypatch.setattr(frontend, "multi_dimensional_attention", fake_multi_dimensional_attention)
    query = torch.arange(10 * 2 * 4, dtype=torch.float32).reshape(1, 10, 2, 4)  # [1,S,H,D]
    key = query.clone()  # [1,S,H_KV,D]
    value = query.clone()  # [1,S,H_KV,D_V]
    metadata = {
        NATTEN_FIXED_MULTI_DIM_FALLBACK_KEY: True,
        "token_layout_list": ((2, 2), (3, 2)),
        "window_size_list": ((2, 2), (3, 2)),
        "stride_list": None,
        "dilation_list": None,
        "is_causal": (True, False),
    }

    output, lse = frontend.multi_dimensional_attention_varlen(
        query=query,
        key=key,
        value=value,
        metadata=metadata,
        return_lse=True,
    )

    assert calls == [(1, 2, 2, 2, 4), (1, 3, 2, 2, 4)]
    torch.testing.assert_close(output, query)
    torch.testing.assert_close(lse, query.new_zeros((1, 10, 2)))


def test_fixed_multi_dim_fallback_isolates_trailing_context_parallel_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    multi_dim_calls: list[Tensor] = []
    padding_calls: list[Tensor] = []

    def fake_multi_dimensional_attention(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        **_kwargs: object,
    ) -> tuple[Tensor, Tensor]:  # query: [B,*X,H,D], returns ([B,*X,H,D],[B,*X,H])
        del key, value
        multi_dim_calls.append(query.clone())
        lse = query.new_zeros(query.shape[:-1])  # [B,*X,H]
        return query, lse

    def fake_attention(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        **_kwargs: object,
    ) -> tuple[Tensor, Tensor]:  # query: [1,S_padding,H,D], returns ([1,S_padding,H,D],[1,S_padding,H,1])
        del key, value
        padding_calls.append(query.clone())
        lse = query.new_zeros((*query.shape[:-1], 1))  # [1,S_padding,H,1]
        return query, lse

    monkeypatch.setattr(frontend, "multi_dimensional_attention", fake_multi_dimensional_attention)
    monkeypatch.setattr(frontend, "attention", fake_attention)
    query = torch.arange(14 * 2 * 4, dtype=torch.float32).reshape(1, 14, 2, 4)  # [1,S,H,D]
    key = query.clone()  # [1,S,H_KV,D]
    value = query.clone()  # [1,S,H_KV,D_V]
    metadata = {
        NATTEN_FIXED_MULTI_DIM_FALLBACK_KEY: True,
        "token_layout_list": ((2, 3), (2, 3)),
        "window_size_list": None,
        "stride_list": None,
        "dilation_list": None,
        "is_causal": (True, False),
    }

    output, lse = frontend.multi_dimensional_attention_varlen(
        query=query,
        key=key,
        value=value,
        metadata=metadata,
        return_lse=True,
    )

    assert [tuple(call.shape) for call in multi_dim_calls] == [(2, 2, 3, 2, 4)]
    assert [tuple(call.shape) for call in padding_calls] == [(1, 2, 2, 4)]
    torch.testing.assert_close(multi_dim_calls[0].reshape(1, 12, 2, 4), query[:, :12])
    torch.testing.assert_close(padding_calls[0], query[:, 12:])
    torch.testing.assert_close(output, query)
    torch.testing.assert_close(lse, query.new_zeros((1, 14, 2)))

    dirty_tail_query = query.clone()  # [1,S,H,D]
    dirty_tail_query[:, 12:] = -12345
    dirty_tail_output, _ = frontend.multi_dimensional_attention_varlen(
        query=dirty_tail_query,
        key=dirty_tail_query,
        value=dirty_tail_query,
        metadata=metadata,
        return_lse=True,
    )
    torch.testing.assert_close(dirty_tail_output[:, :12], output[:, :12])


def test_fixed_multi_dim_fallback_rejects_grad_enabled_tensors() -> None:
    query = torch.zeros((1, 12, 2, 4), requires_grad=True)  # [1,S,H,D]
    metadata = {
        NATTEN_FIXED_MULTI_DIM_FALLBACK_KEY: True,
        "token_layout_list": ((2, 3), (2, 3)),
        "window_size_list": None,
        "stride_list": None,
        "dilation_list": None,
        "is_causal": (True, False),
    }

    with pytest.raises(RuntimeError, match="inference-only"):
        frontend.multi_dimensional_attention_varlen(
            query=query,
            key=query,
            value=query,
            metadata=metadata,
        )
