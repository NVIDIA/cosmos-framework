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

"""Correctness and routing tests for transformer suffix register tokens."""

from __future__ import annotations

from types import MethodType

import pytest
import torch

from cosmos_framework.inference.optimization.tokenizer.dense_runtime import DenseAutoencoderRuntime
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules import (
    SparseMultiHeadAttention,
    SparseMultiHeadRMSNorm,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
    SparseTransformerBase,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _make_sparse(lengths: list[int], *, channels: int = 8, requires_grad: bool = False) -> SparseTensor:
    """Build one ordered image-like sparse batch."""
    coordinates = torch.tensor(  # [T,5]
        [
            [batch_index, 0, token_index, 0, 0]
            for batch_index, length in enumerate(lengths)
            for token_index in range(length)
        ],
        dtype=torch.int32,
    ).reshape(-1, 5)
    features = torch.randn(coordinates.shape[0], channels, dtype=torch.float32)  # [T,D]
    features.requires_grad_(requires_grad)  # [T,D]
    layout: list[slice] = []
    offset = 0
    for length in lengths:
        layout.append(slice(offset, offset + length))
        offset += length
    return SparseTensor(
        feats=features,
        coords=coordinates,
        shape=torch.Size([len(lengths), channels]),
        layout=layout,
        has_special_tokens=False,
    )


def _build_stack(*, dense_train_backend: str = "disabled") -> SparseTransformerBase:
    """Build one small 4+1 register-token transformer stack."""
    return SparseTransformerBase(
        in_channels=8,
        model_channels=8,
        num_blocks=1,
        num_heads=1,
        mlp_channels=16,
        pe_mode="rope",
        qk_rms_norm=False,
        dense_train_backend=dense_train_backend,
        use_ragged_varlen_train_path=True,
        num_learned_register_tokens=4,
        use_zero_input_register_token=True,
        register_token_init_std=0.02,
    )


def test_register_topology_has_four_distinct_parameters_and_no_zero_parameter() -> None:
    """The fifth zero-input token must not enter model, optimizer, EMA, or checkpoint state."""
    with torch.random.fork_rng():
        torch.manual_seed(19)
        stack = _build_stack()

    assert stack.num_register_tokens == 5
    assert stack.register_tokens is not None
    assert stack.register_tokens.shape == (1, 4, 8)
    assert not torch.equal(stack.register_tokens[:, 0], stack.register_tokens[:, 1])
    assert list(key for key in stack.state_dict() if "register" in key) == ["register_tokens"]
    assert sum(parameter.numel() for name, parameter in stack.named_parameters() if "register" in name) == 32


@pytest.mark.parametrize(
    ("kwargs", "error_type", "message"),
    [
        ({"num_learned_register_tokens": -1}, ValueError, "non-negative integer"),
        ({"num_learned_register_tokens": True}, ValueError, "non-negative integer"),
        ({"use_zero_input_register_token": 1}, TypeError, "must be a bool"),
        ({"register_token_init_std": -0.01}, ValueError, "finite and non-negative"),
        ({"register_token_init_std": True}, ValueError, "finite and non-negative"),
        ({"register_token_init_std": None}, ValueError, "finite and non-negative"),
        (
            {"num_learned_register_tokens": 1, "multiscale": {0: {"factor": [1, 1, 1, 1]}}},
            ValueError,
            "not supported with multiscale",
        ),
    ],
)
def test_register_configuration_fails_closed(
    kwargs: dict[str, object],
    error_type: type[Exception],
    message: str,
) -> None:
    """Malformed or unsupported register configurations must fail during construction."""
    base_kwargs: dict[str, object] = {
        "in_channels": 8,
        "model_channels": 8,
        "num_blocks": 1,
        "num_heads": 1,
        "mlp_channels": 16,
    }
    base_kwargs.update(kwargs)
    with pytest.raises(error_type, match=message):
        SparseTransformerBase(**base_kwargs)


def test_qk_norm_default_preserves_historical_unit_vector_formula() -> None:
    """Leaving epsilon unset must remain numerically identical for old checkpoints."""
    norm = SparseMultiHeadRMSNorm(dim=4, heads=2)
    inputs = torch.randn(3, 2, 4, dtype=torch.float32)  # [T,H,D]

    outputs = norm(inputs)  # [T,H,D]
    expected = torch.nn.functional.normalize(inputs, dim=-1) * norm.gamma * norm.scale  # [T,H,D]

    assert torch.equal(outputs, expected)
    assert norm.eps is None


def test_qk_norm_finite_epsilon_matches_true_rms_norm_and_bounds_zero_gradient() -> None:
    """MiniMax-style epsilon must remove the trainable zero-vector singularity."""
    eps = 1e-5
    norm = SparseMultiHeadRMSNorm(dim=4, heads=2, eps=eps)
    inputs = torch.zeros(3, 2, 4, dtype=torch.float32, requires_grad=True)  # [T,H,D]
    upstream = torch.linspace(-1.0, 1.0, inputs.numel()).reshape_as(inputs)  # [T,H,D]

    outputs = norm(inputs)  # [T,H,D]
    expected = torch.nn.functional.rms_norm(inputs, (4,), eps=eps) * norm.gamma  # [T,H,D]
    loss = (outputs * upstream).sum()  # []
    loss.backward()

    assert torch.equal(outputs, expected)
    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()
    assert torch.allclose(inputs.grad, upstream / eps**0.5, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("eps", [0.0, -1e-5, float("inf"), float("nan"), True, "1e-5"])
def test_qk_norm_rejects_invalid_epsilon(eps: object) -> None:
    """Only a finite positive numeric epsilon or None is valid."""
    with pytest.raises(ValueError, match="finite positive number or None"):
        SparseMultiHeadRMSNorm(dim=4, heads=2, eps=eps)  # type: ignore[arg-type]


def test_attention_rejects_epsilon_when_qk_norm_is_disabled() -> None:
    """An epsilon must not silently do nothing when Q/K normalization is off."""
    with pytest.raises(ValueError, match="requires qk_rms_norm=True"):
        SparseMultiHeadAttention(channels=8, num_heads=1, qk_rms_norm=False, qk_rms_norm_eps=1e-5)


def test_stack_propagates_qk_epsilon_without_changing_state_topology() -> None:
    """The epsilon is execution configuration, not checkpoint state."""
    baseline = SparseTransformerBase(
        in_channels=8,
        model_channels=8,
        num_blocks=1,
        num_heads=1,
        mlp_channels=16,
        qk_rms_norm=True,
    )
    finite_eps = SparseTransformerBase(
        in_channels=8,
        model_channels=8,
        num_blocks=1,
        num_heads=1,
        mlp_channels=16,
        qk_rms_norm=True,
        qk_rms_norm_eps=1e-5,
    )

    assert finite_eps.blocks[0].attn.q_rms_norm.eps == 1e-5
    assert finite_eps.blocks[0].attn.k_rms_norm.eps == 1e-5
    assert baseline.state_dict().keys() == finite_eps.state_dict().keys()
    baseline.load_state_dict(finite_eps.state_dict(), strict=True)
    finite_eps.load_state_dict(baseline.state_dict(), strict=True)


def test_exact_zero_register_initialization_does_not_advance_rng_state() -> None:
    """Retrofit-safe zero initialization must not perturb inherited module initialization."""
    base_kwargs: dict[str, object] = {
        "in_channels": 8,
        "model_channels": 8,
        "num_blocks": 1,
        "num_heads": 1,
        "mlp_channels": 16,
        "pe_mode": "rope",
    }
    torch.manual_seed(71)
    stack_without_registers = SparseTransformerBase(**base_kwargs)
    expected_next_random = torch.rand(4)  # [4]

    torch.manual_seed(71)
    stack_with_registers = SparseTransformerBase(
        **base_kwargs,
        num_learned_register_tokens=4,
        use_zero_input_register_token=True,
        register_token_init_std=0.0,
    )
    actual_next_random = torch.rand(4)  # [4]

    assert stack_with_registers.register_tokens is not None
    assert torch.count_nonzero(stack_with_registers.register_tokens).item() == 0
    torch.testing.assert_close(actual_next_random, expected_next_random, rtol=0.0, atol=0.0)
    for key, expected_tensor in stack_without_registers.state_dict().items():
        torch.testing.assert_close(stack_with_registers.state_dict()[key], expected_tensor, rtol=0.0, atol=0.0)


def test_append_orders_learned_then_zero_registers_per_segment_and_strip_restores_identity() -> None:
    """Every segment gets a 4+1 suffix and removal restores caller-owned sparse metadata."""
    stack = _build_stack()
    assert stack.register_tokens is not None
    with torch.no_grad():
        stack.register_tokens.copy_(torch.arange(32, dtype=torch.float32).reshape(1, 4, 8))  # [1,4,D]
    source = _make_sparse([2, 3])

    augmented = stack._append_register_tokens(source)

    assert augmented.get_batch_seq_lens() == [7, 8]
    assert augmented.has_special_tokens()
    for batch_slice in augmented.layout:
        torch.testing.assert_close(
            augmented.feats[batch_slice.stop - 5 : batch_slice.stop - 1],
            stack.register_tokens[0],
        )
        assert torch.count_nonzero(augmented.feats[batch_slice.stop - 1]).item() == 0
        assert bool((augmented.coords[batch_slice.stop - 5 : batch_slice.stop, 1:] == -1).all().item())

    restored = stack._strip_register_tokens(augmented, source)
    torch.testing.assert_close(restored.feats, source.feats)
    assert restored.coords.data_ptr() == source.coords.data_ptr()
    assert restored.layout is source.layout
    assert not restored.has_special_tokens()


def test_ragged_varlen_path_preserves_fast_runner_metadata_and_backpropagates_to_registers() -> None:
    """Ragged training must retain the tensor runner while extending each independent segment."""
    stack = _build_stack(dense_train_backend="varlen")
    stack.train()
    source = _make_sparse([2, 3], requires_grad=True)
    captured: dict[str, object] = {}

    def _mix_segments(
        block: torch.nn.Module,
        feats: torch.Tensor,  # [T+B*K,D]
        q_seqlen: list[int],
        cu_seqlens_q: torch.Tensor,  # [B+1]
        max_q_seqlen: int,
        q_freqs_cis: torch.Tensor | None = None,  # [T+B*K,D_rope]
        checkpoint_override: bool | None = None,
    ) -> torch.Tensor:
        del block, checkpoint_override
        captured["feats"] = feats.detach().clone()  # [T+B*K,D]
        captured["q_seqlen"] = q_seqlen
        captured["cu_seqlens_q"] = cu_seqlens_q.detach().clone()  # [B+1]
        captured["max_q_seqlen"] = max_q_seqlen
        captured["q_freqs_cis"] = None if q_freqs_cis is None else q_freqs_cis.detach().clone()
        mixed_parts: list[torch.Tensor] = []
        for start, end in zip(cu_seqlens_q[:-1].tolist(), cu_seqlens_q[1:].tolist(), strict=True):
            segment = feats[start:end]  # [S+K,D]
            mixed_parts.append(segment + segment.mean(dim=0, keepdim=True))  # [S+K,D]
        return torch.cat(mixed_parts, dim=0)  # [T+B*K,D]

    stack.blocks[0].forward_tensor_no_cache = MethodType(_mix_segments, stack.blocks[0])
    output, hidden_states, cache = SparseTransformerBase.forward(stack, source, collect_hidden_states=False)

    assert hidden_states is None
    assert cache == {}
    assert output.feats.shape == source.feats.shape
    assert output.coords.data_ptr() == source.coords.data_ptr()
    assert output.layout is source.layout
    assert captured["q_seqlen"] == [7, 8]
    torch.testing.assert_close(captured["cu_seqlens_q"], torch.tensor([0, 7, 15], dtype=torch.int32))
    assert captured["max_q_seqlen"] == 8
    block_inputs = captured["feats"]
    assert isinstance(block_inputs, torch.Tensor)
    assert torch.count_nonzero(block_inputs[6]).item() == 0
    assert torch.count_nonzero(block_inputs[14]).item() == 0
    rope = captured["q_freqs_cis"]
    assert isinstance(rope, torch.Tensor)
    torch.testing.assert_close(rope[2:7], torch.ones_like(rope[2:7]))
    torch.testing.assert_close(rope[10:15], torch.ones_like(rope[10:15]))

    output.feats.sum().backward()
    assert source.feats.grad is not None
    assert stack.register_tokens is not None
    assert stack.register_tokens.grad is not None
    assert torch.count_nonzero(stack.register_tokens.grad).item() > 0


def test_sparse_fallback_strips_registers_from_final_and_intermediate_states() -> None:
    """The general SparseTensor path must not leak internal tokens to downstream consumers."""
    stack = _build_stack(dense_train_backend="disabled")
    stack.train()
    source = _make_sparse([2, 3])
    captured_lengths: list[list[int]] = []

    def _forward_no_cache(block: torch.nn.Module, hidden_states: SparseTensor) -> SparseTensor:
        del block
        captured_lengths.append(hidden_states.get_batch_seq_lens())
        return hidden_states.replace(hidden_states.feats + 1.0)  # [B,*S+K,D]

    stack.blocks[0].forward_no_cache = MethodType(_forward_no_cache, stack.blocks[0])
    output, intermediate_states, cache = SparseTransformerBase.forward(stack, source, collect_hidden_states=True)

    assert cache == {}
    assert captured_lengths == [[7, 8]]
    assert output.get_batch_seq_lens() == [2, 3]
    assert output.coords.data_ptr() == source.coords.data_ptr()
    assert intermediate_states is not None
    assert [state.get_batch_seq_lens() for state in intermediate_states] == [[2, 3], [2, 3]]
    assert all(state.coords.data_ptr() == source.coords.data_ptr() for state in intermediate_states)


def test_uniform_batched_training_keeps_dense_backend_with_registers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 4+1 suffix must not silently demote fixed-shape training to sparse attention."""
    import cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder as sparse_autoencoder

    stack = _build_stack(dense_train_backend="batched")
    stack.train()
    source = _make_sparse([3, 3])
    captured: dict[str, object] = {}

    def _record_batched(
        blocks: torch.nn.ModuleList,
        feats: torch.Tensor,  # [B,S+K,D]
        q_freqs_cis: torch.Tensor | None,
        checkpoint_group_size: int = 1,
    ) -> torch.Tensor:
        del blocks, checkpoint_group_size
        captured["shape"] = tuple(feats.shape)
        captured["rope_shape"] = None if q_freqs_cis is None else tuple(q_freqs_cis.shape)
        return feats + 1.0  # [B,S+K,D]

    monkeypatch.setattr(sparse_autoencoder, "run_batched_block_stack", _record_batched)
    output, hidden_states, cache = SparseTransformerBase.forward(stack, source, collect_hidden_states=False)

    assert hidden_states is None
    assert cache == {}
    assert captured == {"shape": (2, 8, 8), "rope_shape": (16, 4)}
    assert output.feats.shape == source.feats.shape
    assert output.coords.data_ptr() == source.coords.data_ptr()


@pytest.mark.parametrize(
    "forward_kwargs",
    [
        {"temporal_causal_mask": True},
        {"kv_cache_size": 4},
    ],
)
def test_register_tokens_reject_ambiguous_causal_or_cached_attention(forward_kwargs: dict[str, object]) -> None:
    """Registers must fail closed where repeated suffix/cache semantics are undefined."""
    stack = _build_stack()
    source = _make_sparse([3])

    with pytest.raises(ValueError, match="Register tokens are not supported"):
        SparseTransformerBase.forward(stack, source, collect_hidden_states=False, **forward_kwargs)


def test_dense_runtime_register_metadata_uses_identity_rope_and_parameter_free_zero_input() -> None:
    """The frozen dense runtime must reproduce the same suffix order and position-zero RoPE."""
    stack = _build_stack()
    feats = torch.randn(2, 3, 8, dtype=torch.float32)  # [B,S,D]
    rope = torch.full((6, 2), 2.0 + 3.0j, dtype=torch.complex64)  # [B*S,D_rope]
    cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)  # [B+1]

    augmented, q_seqlen, new_cu, max_q, augmented_rope = DenseAutoencoderRuntime._append_dense_register_tokens(
        module=stack,
        feats=feats,
        q_seqlen=[3, 3],
        cu_seqlens_q=cu_seqlens,
        max_q_seqlen=3,
        rope_freqs_cis=rope,
    )

    assert augmented.shape == (2, 8, 8)
    assert q_seqlen == [8, 8]
    torch.testing.assert_close(new_cu, torch.tensor([0, 8, 16], dtype=torch.int32))
    assert max_q == 8
    assert stack.register_tokens is not None
    torch.testing.assert_close(augmented[:, 3:7], stack.register_tokens.expand(2, -1, -1))
    assert torch.count_nonzero(augmented[:, 7]).item() == 0
    assert augmented_rope is not None
    batched_rope = augmented_rope.reshape(2, 8, 2)  # [B,S+K,D_rope]
    torch.testing.assert_close(batched_rope[:, :3], rope.reshape(2, 3, 2))
    torch.testing.assert_close(batched_rope[:, 3:], torch.ones_like(batched_rope[:, 3:]))


def test_parameter_free_zero_workspace_preserves_strict_state_topology() -> None:
    """The selected 0+1 workspace must add execution only, never checkpoint state."""
    base_kwargs: dict[str, object] = {
        "in_channels": 8,
        "model_channels": 8,
        "num_blocks": 1,
        "num_heads": 1,
        "mlp_channels": 16,
        "pe_mode": "rope",
        "qk_rms_norm": True,
    }
    baseline = SparseTransformerBase(**base_kwargs)
    workspace = SparseTransformerBase(
        **base_kwargs,
        use_zero_input_register_token=True,
        qk_rms_norm_eps=1e-5,
    )

    assert workspace.num_register_tokens == 1
    assert workspace.register_tokens is None
    assert baseline.state_dict().keys() == workspace.state_dict().keys()
    workspace.load_state_dict(baseline.state_dict(), strict=True)
    baseline.load_state_dict(workspace.state_dict(), strict=True)

    source = _make_sparse([2, 3])
    augmented = workspace._append_register_tokens(source)

    assert augmented.get_batch_seq_lens() == [3, 4]
    assert torch.count_nonzero(augmented.feats[2]).item() == 0
    assert torch.count_nonzero(augmented.feats[6]).item() == 0
    restored = workspace._strip_register_tokens(augmented, source)
    torch.testing.assert_close(restored.feats, source.feats)
    assert restored.coords.data_ptr() == source.coords.data_ptr()
