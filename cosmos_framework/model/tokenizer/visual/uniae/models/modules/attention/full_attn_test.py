# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for sparse full attention helpers."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from cosmos_framework.model.attention.backends import choose_backend
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.full_attn import (
    _build_sparse_temporal_causal_plan,
    _get_sparse_temporal_causal_plan,
    sparse_scaled_dot_product_attention,
    tensor_varlen_scaled_dot_product_attention,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor

pytestmark = [pytest.mark.L0]


def _make_sparse_tensor(coords: list[list[int]], values: list[float]) -> SparseTensor:
    feats = torch.tensor(values, dtype=torch.float32).unsqueeze(1).unsqueeze(1)  # [T,1,1]
    coord_tensor = torch.tensor(coords, dtype=torch.int32)  # [T,5]
    return SparseTensor(feats=feats, coords=coord_tensor)


def test_tensor_varlen_attention_falls_back_to_segmented_sdpa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Packed attention should remain correct when no optimized varlen backend is installed."""
    import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.full_attn as full_attn

    def _reject_backend(**_kwargs: object) -> torch.Tensor:
        raise ValueError(
            "Could not find a compatible Attention backend for this use case / device. "
            "Try running with debug logs to find out why."
        )

    monkeypatch.setattr(full_attn, "i4_attention", _reject_backend)
    q = torch.randn(3, 2, 4, dtype=torch.float32, requires_grad=True)  # [Tq,H,D]
    k = torch.randn(5, 2, 4, dtype=torch.float32, requires_grad=True)  # [Tkv,H,D]
    v = torch.randn(5, 2, 6, dtype=torch.float32, requires_grad=True)  # [Tkv,H,Dv]
    cu_seqlens_q = torch.tensor([0, 2, 3], dtype=torch.int32)  # [B+1]
    cu_seqlens_kv = torch.tensor([0, 3, 5], dtype=torch.int32)  # [B+1]

    actual = tensor_varlen_scaled_dot_product_attention(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_kv,
        max_q_seqlen=2,
        max_kv_seqlen=3,
    )  # [Tq,H,Dv]
    expected_segments = []
    for q_start, q_end, kv_start, kv_end in ((0, 2, 0, 3), (2, 3, 3, 5)):
        segment = F.scaled_dot_product_attention(
            q[q_start:q_end].transpose(0, 1).unsqueeze(0),  # [1,H,Tq,D]
            k[kv_start:kv_end].transpose(0, 1).unsqueeze(0),  # [1,H,Tkv,D]
            v[kv_start:kv_end].transpose(0, 1).unsqueeze(0),  # [1,H,Tkv,Dv]
        )  # [1,H,Tq,Dv]
        expected_segments.append(segment.squeeze(0).transpose(0, 1))  # [Tq,H,Dv]
    expected = torch.cat(expected_segments, dim=0)  # [Tq,H,Dv]

    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)
    actual.square().sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert k.grad is not None and torch.isfinite(k.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()


@pytest.mark.CPU
def test_tensor_varlen_attention_cpu_unavailable_backend_uses_segmented_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    q = torch.randn(3, 2, 4, dtype=torch.float32)  # [Tq,H,D]
    k = torch.randn(5, 2, 4, dtype=torch.float32)  # [Tkv,H,D]
    v = torch.randn(5, 2, 6, dtype=torch.float32)  # [Tkv,H,Dv]
    cu_seqlens_q = torch.tensor([0, 2, 3], dtype=torch.int32)  # [B+1]
    cu_seqlens_kv = torch.tensor([0, 3, 5], dtype=torch.int32)  # [B+1]
    args = (q, k, v, cu_seqlens_q, cu_seqlens_kv)
    kwargs = {"max_q_seqlen": 2, "max_kv_seqlen": 3}

    monkeypatch.delenv("COSMOS_ATTN_BACKENDS", raising=False)
    choose_backend.cache_clear()
    expected = tensor_varlen_scaled_dot_product_attention(*args, **kwargs)

    try:
        monkeypatch.setenv("COSMOS_ATTN_BACKENDS", "cudnn")
        choose_backend.cache_clear()
        actual = tensor_varlen_scaled_dot_product_attention(*args, **kwargs)
    finally:
        choose_backend.cache_clear()

    torch.testing.assert_close(actual, expected)


def test_tensor_varlen_attention_does_not_hide_backend_execution_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only backend-selection failures should activate the portability fallback."""
    import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.full_attn as full_attn

    def _fail_execution(**_kwargs: object) -> torch.Tensor:
        raise RuntimeError("kernel execution failed")

    monkeypatch.setattr(full_attn, "i4_attention", _fail_execution)
    tensor = torch.randn(2, 1, 4)  # [T,H,D]
    cu_seqlens = torch.tensor([0, 2], dtype=torch.int32)  # [B+1]

    with pytest.raises(RuntimeError, match="kernel execution failed"):
        tensor_varlen_scaled_dot_product_attention(
            tensor,
            tensor,
            tensor,
            cu_seqlens,
            cu_seqlens,
            max_q_seqlen=2,
            max_kv_seqlen=2,
        )


def test_tensor_varlen_attention_fallback_preserves_grouped_query_heads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The portability fallback should preserve the frontend's GQA/MQA head contract."""
    import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.full_attn as full_attn

    def _reject_backend(**_kwargs: object) -> torch.Tensor:
        raise ValueError("Could not find a compatible Attention backend for grouped query attention.")

    monkeypatch.setattr(full_attn, "i4_attention", _reject_backend)
    q = torch.randn(3, 4, 4, dtype=torch.float32, requires_grad=True)  # [Tq,Hq,D]
    k = torch.randn(5, 2, 4, dtype=torch.float32, requires_grad=True)  # [Tkv,Hkv,D]
    v = torch.randn(5, 2, 6, dtype=torch.float32, requires_grad=True)  # [Tkv,Hkv,Dv]
    cu_seqlens_q = torch.tensor([0, 2, 3], dtype=torch.int32)  # [B+1]
    cu_seqlens_kv = torch.tensor([0, 3, 5], dtype=torch.int32)  # [B+1]

    actual = tensor_varlen_scaled_dot_product_attention(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_kv,
        max_q_seqlen=2,
        max_kv_seqlen=3,
    )  # [Tq,Hq,Dv]
    expected_segments = []
    for q_start, q_end, kv_start, kv_end in ((0, 2, 0, 3), (2, 3, 3, 5)):
        segment = F.scaled_dot_product_attention(
            q[q_start:q_end].transpose(0, 1).unsqueeze(0),  # [1,Hq,Tq_i,D]
            k[kv_start:kv_end].transpose(0, 1).unsqueeze(0),  # [1,Hkv,Tkv_i,D]
            v[kv_start:kv_end].transpose(0, 1).unsqueeze(0),  # [1,Hkv,Tkv_i,Dv]
            enable_gqa=True,
        )  # [1,Hq,Tq_i,Dv]
        expected_segments.append(segment.squeeze(0).transpose(0, 1))  # [Tq_i,Hq,Dv]
    expected = torch.cat(expected_segments, dim=0)  # [Tq,Hq,Dv]

    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert k.grad is not None and torch.isfinite(k.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()


def test_sparse_temporal_causal_plan_preserves_timestep_blocks_and_batch_isolation() -> None:
    q = _make_sparse_tensor(
        coords=[
            [0, -1, -1, -1, -1],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 1, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
        ],
        values=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )

    plan = _build_sparse_temporal_causal_plan(q)
    cached_plan = _get_sparse_temporal_causal_plan(q)
    reused_plan = _get_sparse_temporal_causal_plan(q)

    assert plan.groups == (
        (0, 1, 0, 1),
        (1, 3, 0, 3),
        (3, 4, 0, 4),
        (4, 5, 4, 5),
        (5, 6, 4, 6),
    )
    assert plan.token_order is None
    assert plan.inverse_token_order is None
    assert reused_plan is cached_plan


class _RejectQuadraticTokenBroadcast(TorchDispatchMode):
    """Reject token-square intermediates before PyTorch can allocate them."""

    token_count: int

    def __init__(self, token_count: int) -> None:
        super().__init__()
        self.token_count = token_count

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        del types
        resolved_kwargs = {} if kwargs is None else kwargs
        flattened_inputs, _ = tree_flatten((args, resolved_kwargs))
        tensor_inputs = [value for value in flattened_inputs if isinstance(value, torch.Tensor)]
        for lhs, rhs in combinations(tensor_inputs, 2):
            try:
                broadcast_shape = torch.broadcast_shapes(lhs.shape, rhs.shape)
            except RuntimeError:
                continue
            if len(broadcast_shape) >= 2 and tuple(broadcast_shape[-2:]) == (self.token_count, self.token_count):
                raise AssertionError(f"Attempted to materialize a {self.token_count}x{self.token_count} tensor.")

        output = func(*args, **resolved_kwargs)
        flattened_outputs, _ = tree_flatten(output)
        for value in flattened_outputs:
            if isinstance(value, torch.Tensor) and value.ndim >= 2:
                assert tuple(value.shape[-2:]) != (self.token_count, self.token_count)
        return output


@pytest.mark.parametrize("num_timesteps", [12, 32])
def test_sparse_temporal_causal_attention_avoids_quadratic_mask_at_supported_token_counts(
    monkeypatch: pytest.MonkeyPatch,
    num_timesteps: int,
) -> None:
    import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.full_attn as full_attn

    tokens_per_timestep = 32 * 32
    token_count = num_timesteps * tokens_per_timestep
    coords = torch.zeros((token_count, 5), dtype=torch.int32)  # [T,5]
    coords[:, 1] = torch.arange(num_timesteps, dtype=torch.int32).repeat_interleave(tokens_per_timestep)  # [T]
    q_feats = torch.arange(token_count, dtype=torch.float32).reshape(token_count, 1, 1)  # [T,1,1]
    q = SparseTensor(feats=q_feats, coords=coords, has_special_tokens=False)
    k = q.replace(q_feats + 1.0)  # [T,1,1]
    v = q.replace(q_feats + 2.0)  # [T,1,1]
    observed_group_shapes: list[tuple[int, int]] = []

    def _fake_group_attention(
        query: torch.Tensor,  # [Tq_group,H,D]
        key: torch.Tensor,  # [Tkv_prefix,H,D]
        value: torch.Tensor,  # [Tkv_prefix,H,Dv]
    ) -> torch.Tensor:  # [Tq_group,H,Dv]
        assert key.untyped_storage().data_ptr() == k.feats.untyped_storage().data_ptr()
        assert value.untyped_storage().data_ptr() == v.feats.untyped_storage().data_ptr()
        observed_group_shapes.append((query.shape[0], key.shape[0]))
        return query

    monkeypatch.setattr(full_attn, "_unmasked_group_scaled_dot_product_attention", _fake_group_attention)
    with _RejectQuadraticTokenBroadcast(token_count):
        output = sparse_scaled_dot_product_attention(q, k, v, temporal_causal_mask=True)

    assert output.feats.shape == q_feats.shape
    assert observed_group_shapes == [
        (tokens_per_timestep, tokens_per_timestep * (timestep + 1)) for timestep in range(num_timesteps)
    ]
    plan = _get_sparse_temporal_causal_plan(q)
    assert len(plan.groups) == num_timesteps
    assert plan.token_order is None
    assert plan.inverse_token_order is None
    assert all(not isinstance(value, torch.Tensor) for value in q.get_spatial_cache().values())


def _legacy_prefix_attention(q: SparseTensor, k: SparseTensor, v: SparseTensor) -> torch.Tensor:
    """Reference the removed prefix-packing implementation for parity tests."""
    output = torch.empty(  # [Tq,H,Dv]
        (q.feats.shape[0], q.feats.shape[1], v.feats.shape[-1]),
        dtype=v.dtype,
        device=v.device,
    )
    for batch_idx in range(q.shape[0]):
        q_slice = q.layout[batch_idx]
        k_slice = k.layout[batch_idx]
        q_times = q.coords[q_slice, 1]  # [Tq_batch]
        k_times = k.coords[k_slice, 1]  # [Tkv_batch]
        q_groups: list[torch.Tensor] = []
        kv_groups: list[torch.Tensor] = []

        q_special = q_times < 0  # [Tq_batch]
        if bool(q_special.any()):
            q_indices = q_special.nonzero(as_tuple=True)[0] + q_slice.start  # [Tq_group]
            kv_indices = (k_times < 0).nonzero(as_tuple=True)[0] + k_slice.start  # [Tkv_group]
            if kv_indices.numel() == 0:
                kv_indices = q_indices
            q_groups.append(q_indices)
            kv_groups.append(kv_indices)

        valid_q_times = q_times[q_times >= 0]  # [Tq_regular]
        for timestep in torch.unique(valid_q_times, sorted=True).tolist():
            q_indices = (q_times == timestep).nonzero(as_tuple=True)[0] + q_slice.start  # [Tq_group]
            kv_indices = ((k_times < 0) | (k_times <= timestep)).nonzero(as_tuple=True)[0]  # [Tkv_group]
            kv_indices = kv_indices + k_slice.start  # [Tkv_group]
            q_groups.append(q_indices)
            kv_groups.append(kv_indices)

        for q_indices, kv_indices in zip(q_groups, kv_groups):
            q_group = q.feats.index_select(0, q_indices).permute(1, 0, 2).unsqueeze(0)  # [1,H,Tq_group,D]
            k_group = k.feats.index_select(0, kv_indices).permute(1, 0, 2).unsqueeze(0)  # [1,H,Tkv_group,D]
            v_group = v.feats.index_select(0, kv_indices).permute(1, 0, 2).unsqueeze(0)  # [1,H,Tkv_group,Dv]
            attended = F.scaled_dot_product_attention(  # [1,H,Tq_group,Dv]
                q_group,
                k_group,
                v_group,
                dropout_p=0.0,
                is_causal=False,
            )
            attended = attended.squeeze(0).permute(1, 0, 2)  # [Tq_group,H,Dv]
            output[q_indices] = attended
    return output  # [Tq,H,Dv]


def test_sparse_temporal_causal_attention_matches_prefix_outputs_and_gradients() -> None:
    torch.manual_seed(7)
    coords = torch.tensor(  # [T,5]
        [
            [0, 1, 0, 0, 0],
            [0, -1, -1, -1, -1],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 0, 0, 0, 0],
        ],
        dtype=torch.int32,
    )
    base_q = torch.randn(6, 2, 4, dtype=torch.float64)  # [T,H,D]
    base_k = torch.randn(6, 2, 4, dtype=torch.float64)  # [T,H,D]
    base_v = torch.randn(6, 2, 3, dtype=torch.float64)  # [T,H,Dv]
    probe = torch.randn(6, 2, 3, dtype=torch.float64)  # [T,H,Dv]

    new_q_feats = base_q.clone().requires_grad_()  # [T,H,D]
    new_k_feats = base_k.clone().requires_grad_()  # [T,H,D]
    new_v_feats = base_v.clone().requires_grad_()  # [T,H,Dv]
    new_q = SparseTensor(feats=new_q_feats, coords=coords, has_special_tokens=True)
    new_k = SparseTensor(feats=new_k_feats, coords=coords, has_special_tokens=True)
    new_v = SparseTensor(feats=new_v_feats, coords=coords, has_special_tokens=True)
    plan = _build_sparse_temporal_causal_plan(new_q)
    expected_token_order = torch.tensor([1, 2, 3, 0, 5, 4])  # [T]
    expected_inverse_token_order = torch.tensor([3, 0, 1, 2, 5, 4])  # [T]
    assert torch.equal(plan.token_order, expected_token_order)
    assert torch.equal(plan.inverse_token_order, expected_inverse_token_order)
    new_output = sparse_scaled_dot_product_attention(  # [T,H,Dv]
        new_q,
        new_k,
        new_v,
        temporal_causal_mask=True,
    ).feats
    new_loss = (new_output * probe).sum()  # []
    new_gradients = torch.autograd.grad(  # ([T,H,D],[T,H,D],[T,H,Dv])
        new_loss,
        (new_q_feats, new_k_feats, new_v_feats),
    )

    ref_q_feats = base_q.clone().requires_grad_()  # [T,H,D]
    ref_k_feats = base_k.clone().requires_grad_()  # [T,H,D]
    ref_v_feats = base_v.clone().requires_grad_()  # [T,H,Dv]
    ref_q = SparseTensor(feats=ref_q_feats, coords=coords, has_special_tokens=True)
    ref_k = SparseTensor(feats=ref_k_feats, coords=coords, has_special_tokens=True)
    ref_v = SparseTensor(feats=ref_v_feats, coords=coords, has_special_tokens=True)
    ref_output = _legacy_prefix_attention(ref_q, ref_k, ref_v)  # [T,H,Dv]
    ref_loss = (ref_output * probe).sum()  # []
    ref_gradients = torch.autograd.grad(  # ([T,H,D],[T,H,D],[T,H,Dv])
        ref_loss,
        (ref_q_feats, ref_k_feats, ref_v_feats),
    )

    torch.testing.assert_close(new_output, ref_output, atol=1e-12, rtol=1e-12)
    for new_gradient, ref_gradient in zip(new_gradients, ref_gradients):
        torch.testing.assert_close(new_gradient, ref_gradient, atol=1e-12, rtol=1e-12)
