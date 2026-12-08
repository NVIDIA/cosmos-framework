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

"""Correctness and fail-closed tests for ragged tensor-varlen training."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal

import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.compatibility.diffusers import uniae as uniae_compat
from cosmos_framework.model.tokenizer.visual.uniae.models import dense_backends, sparse_autoencoder
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks import (
    SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER,
    SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY,
)
from cosmos_framework.runtime.manifests import tokenizer_uniae

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _make_sparse(
    lengths: list[int],
    *,
    channels: int = 8,
    requires_grad: bool = False,
    has_special_tokens: bool = False,
) -> SparseTensor:
    """Build one ordered ragged image-like sparse batch."""
    coords_list = [
        [batch_index, 0, token_index, 0, 0]
        for batch_index, length in enumerate(lengths)
        for token_index in range(length)
    ]
    coords = torch.tensor(coords_list, dtype=torch.int32).reshape(-1, 5)  # [T,5]
    feats = torch.randn(coords.shape[0], channels, dtype=torch.float32)  # [T,C]
    feats.requires_grad_(requires_grad)  # [T,C]
    layout: list[slice] = []
    offset = 0
    for length in lengths:
        layout.append(slice(offset, offset + length))
        offset += length
    return SparseTensor(
        feats=feats,
        coords=coords,
        shape=torch.Size([len(lengths), channels]),
        layout=layout,
        has_special_tokens=has_special_tokens,
    )


class _TensorBlock(torch.nn.Module):
    """Minimal tensor block used to inspect the shape-preserving runner."""

    def __init__(self, increment: float = 1.0) -> None:
        super().__init__()
        self.increment = increment
        self.input_shapes: list[tuple[int, ...]] = []

    def forward_tensor_no_cache(
        self,
        feats: torch.Tensor,  # [T,D]
        q_seqlen: list[int],
        cu_seqlens_q: torch.Tensor,  # [B+1]
        max_q_seqlen: int,
        q_freqs_cis: torch.Tensor | None = None,  # [T,D_rope]
        checkpoint_override: bool | None = None,
    ) -> torch.Tensor:  # returns: [T,D]
        del q_seqlen, cu_seqlens_q, max_q_seqlen, q_freqs_cis, checkpoint_override
        self.input_shapes.append(tuple(feats.shape))
        return feats + self.increment  # [T,D]


@pytest.mark.parametrize("input_shape", [(8, 4), (2, 4, 4)])
def test_varlen_runner_preserves_two_or_three_dimensional_shape(input_shape: tuple[int, ...]) -> None:
    """The generalized runner must flatten internally and restore the input rank."""
    feats = torch.zeros(input_shape, dtype=torch.float32)  # [T,D] or [B,S,D]
    cu_seqlens = torch.tensor([0, 4, 8], dtype=torch.int32)  # [B+1]
    blocks = torch.nn.ModuleList([_TensorBlock(1.0), _TensorBlock(2.0)])

    output = dense_backends.run_varlen_block_stack(  # [T,D] or [B,S,D]
        blocks,
        feats,
        q_seqlen=[4, 4],
        cu_seqlens_q=cu_seqlens,
        max_q_seqlen=4,
    )

    assert output.shape == feats.shape
    torch.testing.assert_close(output, torch.full_like(feats, 3.0))
    assert [block.input_shapes for block in blocks] == [[(8, 4)], [(8, 4)]]


@pytest.mark.parametrize("invalid_shape", [(8,), (1, 2, 3, 4)])
def test_varlen_runner_rejects_every_unsupported_rank(invalid_shape: tuple[int, ...]) -> None:
    """Unexpected ranks must fail before invoking a transformer block."""
    feats = torch.zeros(invalid_shape, dtype=torch.float32)  # [*S]
    cu_seqlens = torch.tensor([0, feats.shape[0]], dtype=torch.int32)  # [B+1]
    with pytest.raises(ValueError, match=r"expects \[T, D\] or \[B, S, D\]"):
        dense_backends.run_varlen_block_stack(
            torch.nn.ModuleList([_TensorBlock()]),
            feats,
            q_seqlen=[feats.shape[0]],
            cu_seqlens_q=cu_seqlens,
            max_q_seqlen=feats.shape[0],
        )


def _build_routing_stack(
    *,
    dense_backend: Literal["disabled", "varlen", "batched"] = "varlen",
    use_ragged_varlen_train_path: bool = True,
) -> sparse_autoencoder.SparseTransformerBase:
    """Build a small production stack for path-admission tests."""
    stack = sparse_autoencoder.SparseTransformerBase(
        in_channels=8,
        model_channels=8,
        num_blocks=1,
        num_heads=1,
        mlp_channels=16,
        pe_mode="rope",
        use_checkpoint=False,
        qk_rms_norm=False,
        dense_train_backend=dense_backend,
        use_ragged_varlen_train_path=use_ragged_varlen_train_path,
    )
    stack.train()
    return stack


def _install_routing_spies(
    stack: sparse_autoencoder.SparseTransformerBase,
) -> tuple[list[dict[str, object]], list[SparseTensor]]:
    """Record tensor and sparse invocations without changing sparse metadata."""
    tensor_calls: list[dict[str, object]] = []
    sparse_calls: list[SparseTensor] = []
    block = stack.blocks[0]

    def _tensor_forward(
        feats: torch.Tensor,  # [T,D] or [B,S,D]
        q_seqlen: list[int],
        cu_seqlens_q: torch.Tensor,  # [B+1]
        max_q_seqlen: int,
        q_freqs_cis: torch.Tensor | None = None,  # [T,D_rope]
        checkpoint_override: bool | None = None,
    ) -> torch.Tensor:  # returns: [T,D] or [B,S,D]
        del checkpoint_override
        tensor_calls.append(
            {
                "shape": tuple(feats.shape),
                "q_seqlen": q_seqlen,
                "cu_seqlens_q": cu_seqlens_q,
                "max_q_seqlen": max_q_seqlen,
                "q_freqs_cis": q_freqs_cis,
            }
        )
        return feats + 0.25  # [T,D] or [B,S,D]

    def _sparse_forward(
        x: SparseTensor,
        kv_cache: dict[str, SparseTensor] | None = None,
        kv_cache_size: int | None = None,
        kv_cache_detach: bool = True,
        temporal_causal_mask: bool = False,
    ) -> tuple[SparseTensor, dict[str, SparseTensor]]:
        del kv_cache, kv_cache_size, kv_cache_detach, temporal_causal_mask
        sparse_calls.append(x)
        return x.replace(x.feats + 0.25), {}  # [B,*S,D]

    def _sparse_forward_no_cache(
        x: SparseTensor,
        temporal_causal_mask: bool = False,
        checkpoint_override: bool | None = None,
    ) -> SparseTensor:
        del temporal_causal_mask, checkpoint_override
        sparse_calls.append(x)
        return x.replace(x.feats + 0.25)  # [B,*S,D]

    block.forward_tensor_no_cache = _tensor_forward  # type: ignore[method-assign]
    block.forward = _sparse_forward  # type: ignore[method-assign]
    block.forward_no_cache = _sparse_forward_no_cache  # type: ignore[method-assign]
    return tensor_calls, sparse_calls


def test_enabled_ragged_path_reuses_shared_metadata_and_preserves_sparse_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A qualifying ragged batch must reuse legacy RoPE and retain sparse identity/cache."""
    stack = _build_routing_stack()
    sample = _make_sparse([5, 3])
    sentinel = object()
    sample.register_spatial_cache("sentinel", sentinel)
    cached_cu_seqlens = sample.get_cu_seqlens(device=sample.device)  # [B+1]
    rope = stack.blocks[0].attn.rope
    original_compute_freqs_cis = rope.compute_freqs_cis
    computed_rope: list[torch.Tensor] = []

    def _compute_freqs_cis(
        positions: torch.Tensor,  # [T,4]
        has_special_tokens: bool | None = None,
    ) -> torch.Tensor:  # returns: [T,D_rope]
        freqs_cis = original_compute_freqs_cis(positions, has_special_tokens=has_special_tokens)  # [T,D_rope]
        computed_rope.append(freqs_cis)
        return freqs_cis  # [T,D_rope]

    monkeypatch.setattr(rope, "compute_freqs_cis", _compute_freqs_cis)
    tensor_calls, sparse_calls = _install_routing_spies(stack)

    output, hidden_states, kv_cache = stack(sample, collect_hidden_states=False)

    assert hidden_states is None
    assert kv_cache == {}
    assert sparse_calls == []
    assert len(tensor_calls) == 1
    assert tensor_calls[0]["shape"] == (8, 8)
    assert tensor_calls[0]["q_seqlen"] == [5, 3]
    assert tensor_calls[0]["max_q_seqlen"] == 5
    assert tensor_calls[0]["cu_seqlens_q"] is cached_cu_seqlens
    assert len(computed_rope) == 1
    assert tensor_calls[0]["q_freqs_cis"] is computed_rope[0]
    assert output.coords.data_ptr() == sample.coords.data_ptr()
    assert output.layout is sample.layout
    assert output.get_spatial_cache("sentinel") is sentinel
    assert sample.get_spatial_cache("sentinel") is sentinel
    assert sample.get_cu_seqlens(device=sample.device) is cached_cu_seqlens


def test_uniform_batch_keeps_established_order_and_exact_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """Flag-off/on uniform paths must compute RoPE before conversion and remain exact."""
    control = _build_routing_stack(use_ragged_varlen_train_path=False)
    candidate = deepcopy(control)
    candidate.use_ragged_varlen_train_path = True
    control_sample = _make_sparse([4, 4])
    candidate_sample = SparseTensor(
        feats=control_sample.feats.detach().clone(),
        coords=control_sample.coords.clone(),
        shape=control_sample.shape,
        layout=list(control_sample.layout),
        has_special_tokens=False,
    )
    control_tensor_calls, control_sparse_calls = _install_routing_spies(control)
    candidate_tensor_calls, candidate_sparse_calls = _install_routing_spies(candidate)
    events: list[str] = []
    original_dense_conversion = sparse_autoencoder._sparse_tensor_to_dense_batch_tokens

    def _record_dense_conversion(sparse_tensor: SparseTensor) -> tuple[torch.Tensor, bool] | None:
        events.append("dense_conversion")
        return original_dense_conversion(sparse_tensor)

    def _record_rope_compute(stack: sparse_autoencoder.SparseTransformerBase) -> None:
        rope = stack.blocks[0].attn.rope
        original_compute_freqs_cis = rope.compute_freqs_cis

        def _compute_freqs_cis(
            positions: torch.Tensor,  # [T,4]
            has_special_tokens: bool | None = None,
        ) -> torch.Tensor:  # returns: [T,D_rope]
            events.append("rope")
            return original_compute_freqs_cis(positions, has_special_tokens=has_special_tokens)  # [T,D_rope]

        monkeypatch.setattr(rope, "compute_freqs_cis", _compute_freqs_cis)

    monkeypatch.setattr(sparse_autoencoder, "_sparse_tensor_to_dense_batch_tokens", _record_dense_conversion)
    _record_rope_compute(control)
    _record_rope_compute(candidate)

    control_output, _, _ = control(control_sample, collect_hidden_states=False)
    control_events = list(events)
    events.clear()
    candidate_output, _, _ = candidate(candidate_sample, collect_hidden_states=False)
    candidate_events = list(events)

    assert control_events == candidate_events == ["rope", "dense_conversion"]
    assert control_sparse_calls == candidate_sparse_calls == []
    assert len(control_tensor_calls) == len(candidate_tensor_calls) == 1
    assert control_tensor_calls[0]["shape"] == candidate_tensor_calls[0]["shape"] == (8, 8)
    assert torch.equal(candidate_output.feats, control_output.feats)
    assert candidate_output.get_batch_seq_lens() == control_output.get_batch_seq_lens() == [4, 4]


def test_default_off_ragged_batch_keeps_legacy_rope_then_sparse_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default-off ragged work must retain one pre-conversion RoPE computation."""
    stack = _build_routing_stack(use_ragged_varlen_train_path=False)
    sample = _make_sparse([5, 3])
    tensor_calls, sparse_calls = _install_routing_spies(stack)
    events: list[str] = []
    rope = stack.blocks[0].attn.rope
    original_compute_freqs_cis = rope.compute_freqs_cis
    original_dense_conversion = sparse_autoencoder._sparse_tensor_to_dense_batch_tokens

    def _compute_freqs_cis(
        positions: torch.Tensor,  # [T,4]
        has_special_tokens: bool | None = None,
    ) -> torch.Tensor:  # returns: [T,D_rope]
        events.append("rope")
        return original_compute_freqs_cis(positions, has_special_tokens=has_special_tokens)  # [T,D_rope]

    def _record_dense_conversion(sparse_tensor: SparseTensor) -> tuple[torch.Tensor, bool] | None:
        events.append("dense_conversion")
        return original_dense_conversion(sparse_tensor)

    monkeypatch.setattr(rope, "compute_freqs_cis", _compute_freqs_cis)
    monkeypatch.setattr(sparse_autoencoder, "_sparse_tensor_to_dense_batch_tokens", _record_dense_conversion)

    output, _, _ = stack(sample, collect_hidden_states=False)

    assert events == ["rope", "dense_conversion"]
    assert output.get_batch_seq_lens() == [5, 3]
    assert tensor_calls == []
    assert len(sparse_calls) == 1


@pytest.mark.parametrize(
    "fallback",
    [
        "compile",
        "debug_capture",
        "hidden_states",
        "kv_cache",
        "temporal_mask",
        "special_tokens",
        "multiscale",
        "cross_attention",
        "missing_tensor_forward",
        "batched_backend",
        "disabled_backend",
        "empty_segment",
        "noncontiguous_layout",
        "strided_layout",
    ],
)
def test_ragged_path_fails_closed_for_every_unsupported_mode(
    fallback: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every excluded mode must retain the established sparse block route."""
    dense_backend: Literal["disabled", "varlen", "batched"] = "varlen"
    if fallback == "batched_backend":
        dense_backend = "batched"
    elif fallback == "disabled_backend":
        dense_backend = "disabled"
    stack = _build_routing_stack(dense_backend=dense_backend)
    lengths = [5, 0] if fallback == "empty_segment" else [5, 3]
    sample = _make_sparse(lengths, has_special_tokens=fallback == "special_tokens")
    if fallback == "noncontiguous_layout":
        sample._layout = [slice(0, 5), slice(4, 7)]
    elif fallback == "strided_layout":
        sample._layout = [slice(0, 5), slice(5, 8, 2)]
    tensor_calls, sparse_calls = _install_routing_spies(stack)
    block = stack.blocks[0]

    collect_hidden_states = fallback == "hidden_states"
    kv_cache_size = 1 if fallback == "kv_cache" else None
    temporal_causal_mask = fallback == "temporal_mask"
    if fallback == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif fallback == "debug_capture":
        block.attn._debug_capture_enabled = True
    elif fallback == "multiscale":
        block.multiscale = {}
    elif fallback == "cross_attention":
        block.attn._type = "cross"
    elif fallback == "missing_tensor_forward":
        block.forward_tensor_no_cache = None  # type: ignore[method-assign]
    output, hidden_states, _ = stack(
        sample,
        kv_cache_size=kv_cache_size,
        temporal_causal_mask=temporal_causal_mask,
        collect_hidden_states=collect_hidden_states,
    )

    assert output.get_batch_seq_lens() == lengths
    assert tensor_calls == []
    assert len(sparse_calls) == 1
    assert (hidden_states is not None) == collect_hidden_states


def _install_equivalent_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the same differentiable attention expression on sparse and tensor routes."""
    import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

    def _sparse_attention(
        q: SparseTensor,  # [B,*S,H,D]
        k: SparseTensor,  # [B,*S,H,D]
        v: SparseTensor,  # [B,*S,H,D]
        *,
        temporal_causal_mask: bool = False,
        **kwargs: object,
    ) -> SparseTensor:
        del temporal_causal_mask, kwargs
        output = q.feats + 0.25 * k.feats + 0.5 * v.feats  # [T,H,D]
        return q.replace(output)  # [B,*S,H,D]

    def _tensor_attention(
        q: torch.Tensor,  # [T,H,D]
        k: torch.Tensor,  # [T,H,D]
        v: torch.Tensor,  # [T,H,D]
        cu_seqlens_q: torch.Tensor,  # [B+1]
        cu_seqlens_kv: torch.Tensor,  # [B+1]
        max_q_seqlen: int,
        max_kv_seqlen: int,
    ) -> torch.Tensor:  # returns: [T,H,D]
        del cu_seqlens_q, cu_seqlens_kv, max_q_seqlen, max_kv_seqlen
        return q + 0.25 * k + 0.5 * v  # [T,H,D]

    monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _sparse_attention)
    monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _tensor_attention)


def _instrument_dropout(stack: sparse_autoencoder.SparseTransformerBase) -> None:
    """Add identical stochastic work to sparse and tensor MLP routes."""
    for block in stack.blocks:
        original_sparse_forward = block.mlp.forward
        original_tensor_forward = block.mlp.forward_tensor

        def _sparse_mlp(
            x: SparseTensor,
            *,
            _forward: Any = original_sparse_forward,
        ) -> SparseTensor:
            dropped = F.dropout(x.feats, p=0.25, training=True)  # [T,C]
            return _forward(x.replace(dropped))  # [B,*S,C]

        def _tensor_mlp(
            feats: torch.Tensor,  # [T,C]
            *,
            _forward: Any = original_tensor_forward,
        ) -> torch.Tensor:  # returns: [T,C]
            dropped = F.dropout(feats, p=0.25, training=True)  # [T,C]
            return _forward(dropped)  # [T,C]

        block.mlp.forward = _sparse_mlp  # type: ignore[method-assign]
        block.mlp.forward_tensor = _tensor_mlp  # type: ignore[method-assign]


def _run_encoder_backward(
    encoder: tokenizer_uniae.Encoder,
    sample: SparseTensor,
    rng_state: torch.Tensor,  # [R]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor | None]]:
    """Run one stochastic checkpointed encoder step and capture observables."""
    torch.set_rng_state(rng_state.clone())
    output, _ = encoder(sample)  # [B,*S,C]
    loss = output.feats.float().square().mean()  # []
    loss.backward()
    assert sample.feats.grad is not None
    gradients = {
        name: None if parameter.grad is None else parameter.grad.detach().clone()  # [*P]
        for name, parameter in encoder.named_parameters()
    }
    return (
        output.feats.detach().clone(),  # [T,C]
        loss.detach().clone(),  # []
        sample.feats.grad.detach().clone(),  # [T,C]
        gradients,
    )


@pytest.mark.parametrize(
    "checkpoint_scope",
    [SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY, SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER],
)
def test_ragged_varlen_matches_sparse_outputs_loss_all_gradients_and_rng(
    checkpoint_scope: Literal["mlp_only", "full_layer"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The candidate must preserve both production stochastic checkpoint scopes."""
    _install_equivalent_attention(monkeypatch)
    torch.manual_seed(11)
    control = tokenizer_uniae.Encoder(
        in_channels=8,
        model_channels=8,
        num_blocks=3,
        num_heads=1,
        mlp_channels=16,
        pe_mode="rope",
        use_checkpoint=True,
        qk_rms_norm=False,
        dense_train_backend="varlen",
        use_ragged_varlen_train_path=False,
        checkpoint_group_size=4,
        gradient_checkpoint_scope=checkpoint_scope,
    )
    candidate = deepcopy(control)
    candidate.use_ragged_varlen_train_path = True
    control.train()
    candidate.train()
    _instrument_dropout(control)
    _instrument_dropout(candidate)
    base_sample = _make_sparse([5, 3])
    control_sample = base_sample.replace(base_sample.feats.detach().clone().requires_grad_(True))
    candidate_sample = base_sample.replace(base_sample.feats.detach().clone().requires_grad_(True))
    torch.manual_seed(29)
    initial_rng_state = torch.get_rng_state().clone()  # [R]

    control_result = _run_encoder_backward(control, control_sample, initial_rng_state)
    control_rng_state = torch.get_rng_state().clone()  # [R]
    candidate_result = _run_encoder_backward(candidate, candidate_sample, initial_rng_state)
    candidate_rng_state = torch.get_rng_state().clone()  # [R]

    for candidate_tensor, control_tensor in zip(candidate_result[:3], control_result[:3]):
        torch.testing.assert_close(candidate_tensor, control_tensor, atol=1e-6, rtol=1e-6)
    candidate_gradients = candidate_result[3]
    control_gradients = control_result[3]
    assert candidate_gradients.keys() == control_gradients.keys()
    for name, control_gradient in control_gradients.items():
        candidate_gradient = candidate_gradients[name]
        assert (candidate_gradient is None) == (control_gradient is None), name
        if control_gradient is not None:
            assert candidate_gradient is not None
            torch.testing.assert_close(candidate_gradient, control_gradient, atol=1e-6, rtol=1e-6, msg=name)
    assert torch.equal(candidate_rng_state, control_rng_state)


def test_ragged_flag_preserves_state_and_parameter_identity() -> None:
    """The admission flag must add no parameters, buffers, or checkpoint keys."""
    control = tokenizer_uniae.Encoder(
        in_channels=8,
        model_channels=8,
        num_blocks=2,
        num_heads=1,
        mlp_channels=16,
        pe_mode="rope",
        dense_train_backend="varlen",
        use_ragged_varlen_train_path=False,
    )
    candidate = tokenizer_uniae.Encoder(
        in_channels=8,
        model_channels=8,
        num_blocks=2,
        num_heads=1,
        mlp_channels=16,
        pe_mode="rope",
        dense_train_backend="varlen",
        use_ragged_varlen_train_path=True,
    )

    assert dict(control.named_parameters()).keys() == dict(candidate.named_parameters()).keys()
    assert dict(control.named_buffers()).keys() == dict(candidate.named_buffers()).keys()
    assert control.state_dict().keys() == candidate.state_dict().keys()
    candidate.load_state_dict(control.state_dict(), strict=True)


def test_ragged_runner_preserves_mlp_only_and_partial_group_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flat ragged inputs must retain C009 encoder and C002 decoder boundaries."""
    _install_equivalent_attention(monkeypatch)
    checkpoint_functions: list[str] = []
    checkpoint_group_sizes: list[int] = []

    def _eager_checkpoint(function: Any, *args: Any, **kwargs: Any) -> Any:
        del kwargs
        checkpoint_functions.append(getattr(function, "__name__", function.__class__.__name__))
        blocks = getattr(function, "keywords", {}).get("blocks")
        if blocks is not None:
            checkpoint_group_sizes.append(len(blocks))
        return function(*args)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _eager_checkpoint)
    sample = _make_sparse([5, 3])
    encoder = sparse_autoencoder.SparseTransformerBase(
        in_channels=8,
        model_channels=8,
        num_blocks=27,
        num_heads=1,
        mlp_channels=16,
        pe_mode="rope",
        use_checkpoint=True,
        qk_rms_norm=False,
        dense_train_backend="varlen",
        use_ragged_varlen_train_path=True,
        checkpoint_group_size=4,
        gradient_checkpoint_scope=SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY,
    )
    encoder.train()
    encoder(sample, collect_hidden_states=False)
    assert checkpoint_functions == ["_forward_tensor_no_cache_mlp_residual"] * 27
    assert checkpoint_group_sizes == []

    checkpoint_functions.clear()
    decoder = sparse_autoencoder.SparseTransformerBase(
        in_channels=8,
        model_channels=8,
        num_blocks=27,
        num_heads=1,
        mlp_channels=16,
        pe_mode="rope",
        use_checkpoint=True,
        qk_rms_norm=False,
        dense_train_backend="varlen",
        use_ragged_varlen_train_path=True,
        checkpoint_group_size=4,
        gradient_checkpoint_scope=SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER,
    )
    decoder.train()
    decoder(sample, collect_hidden_states=False)
    assert checkpoint_functions == ["partial"] * 7
    assert checkpoint_group_sizes == [4, 4, 4, 4, 4, 4, 3]


def test_autoencoder_threads_ragged_flag_only_to_trainable_vision_stacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Student encoder and both decoders opt in while the frozen teacher does not."""
    encoder_kwargs: list[dict[str, object]] = []
    decoder_kwargs: list[dict[str, object]] = []

    class _SpyEncoder(torch.nn.Module):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__()
            del args
            encoder_kwargs.append(dict(kwargs))

    class _SpyDecoder(torch.nn.Module):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__()
            del args
            decoder_kwargs.append(dict(kwargs))

    class _FakeSiglip(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_model = torch.nn.Identity()
            self.text_model = torch.nn.Identity()
            self.logit_scale = torch.nn.Parameter(torch.tensor(1.0))  # []
            self.logit_bias = torch.nn.Parameter(torch.tensor(0.0))  # []

    monkeypatch.setattr(tokenizer_uniae, "Encoder", _SpyEncoder)
    monkeypatch.setattr(sparse_autoencoder, "Decoder", _SpyDecoder)
    monkeypatch.setattr(
        tokenizer_uniae.Siglip2Model,
        "from_pretrained",
        lambda *args, **kwargs: _FakeSiglip(),
    )

    model = uniae_compat.AutoencoderKL(
        patch_size=(1, 1, 1),
        in_channels=1,
        out_channels=1,
        latent_channels=1,
        encoder_model_channels=8,
        encoder_num_blocks=1,
        encoder_num_heads=1,
        encoder_mlp_channels=8,
        decoder_model_channels=8,
        decoder_num_blocks=1,
        decoder_num_heads=1,
        decoder_mlp_channels=8,
        use_decoder=True,
        use_quantizer=False,
        use_text_alignment=True,
        use_dual_latent=True,
        encoder_dense_train_backend="varlen",
        decoder_dense_train_backend="varlen",
        use_ragged_varlen_train_path=True,
    )

    assert model.use_ragged_varlen_train_path is True
    assert len(encoder_kwargs) == 2
    assert encoder_kwargs[0]["use_ragged_varlen_train_path"] is True
    assert "use_ragged_varlen_train_path" not in encoder_kwargs[1]
    assert len(decoder_kwargs) == 2
    assert all(kwargs["use_ragged_varlen_train_path"] is True for kwargs in decoder_kwargs)
