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

"""Exactness tests for default-off grouped vision activation checkpoints."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.compatibility.diffusers.uniae import AutoencoderKL
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks import (
    SparseTransformerBlock,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
    AutoencoderKLConfig,
    Decoder,
    SparseTransformerBase,
)
from cosmos_framework.runtime.manifests.tokenizer_uniae import Encoder

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _build_stochastic_stack(
    *,
    stack_kind: str,
    dense_train_backend: str,
    checkpoint_group_size: int,
    num_blocks: int = 4,
) -> Encoder | Decoder:
    """Build a small vision stack whose checkpoint bodies consume CPU RNG."""
    common_kwargs: dict[str, object] = {
        "in_channels": 1,
        "model_channels": 1,
        "num_blocks": num_blocks,
        "num_heads": 1,
        "mlp_channels": 2,
        "pe_mode": "ape",
        "use_checkpoint": True,
        "qk_rms_norm": False,
        "use_bias": False,
        "use_rms_norm": True,
        "dense_train_backend": dense_train_backend,
        "checkpoint_group_size": checkpoint_group_size,
    }
    if stack_kind == "encoder":
        stack: Encoder | Decoder = Encoder(**cast(Any, common_kwargs))
    elif stack_kind == "decoder":
        stack = Decoder(out_channels=1, **cast(Any, common_kwargs))
    else:
        raise ValueError(f"Unsupported stack kind: {stack_kind!r}.")

    for block_module in stack.blocks:
        assert isinstance(block_module, SparseTransformerBlock)

        def _stochastic_sparse_forward(
            sparse_input: SparseTensor,
            temporal_causal_mask: bool = False,
            *,
            block: SparseTransformerBlock = block_module,
        ) -> SparseTensor:
            del temporal_causal_mask
            dropped_feats = F.dropout(sparse_input.feats, p=0.25, training=block.training)  # [T,C]
            mlp_output = block.mlp(sparse_input.replace(dropped_feats))  # [B,*S,C]
            return sparse_input + mlp_output  # [B,*S,C]

        def _stochastic_tensor_forward(
            feats: torch.Tensor,
            q_seqlen: list[int],
            cu_seqlens_q: torch.Tensor,
            max_q_seqlen: int,
            q_freqs_cis: torch.Tensor | None = None,
            *,
            block: SparseTransformerBlock = block_module,
        ) -> torch.Tensor:
            del q_seqlen, cu_seqlens_q, max_q_seqlen, q_freqs_cis
            dropped_feats = F.dropout(feats, p=0.25, training=block.training)  # [T,C]
            return feats + block.mlp.forward_tensor(dropped_feats)  # [T,C]

        block_module._forward_no_cache = _stochastic_sparse_forward  # type: ignore[method-assign]
        block_module._forward_tensor_no_cache = _stochastic_tensor_forward  # type: ignore[method-assign]
    stack.train()
    return stack


def _make_sample(token_count: int = 6) -> SparseTensor:
    """Build one uniform sparse sample with gradients attached by the runner."""
    coords = torch.tensor(  # [T,4]
        [[0, 0, token_index, 0] for token_index in range(token_count)],
        dtype=torch.int32,
    )
    feats = torch.linspace(-1.0, 1.0, token_count, dtype=torch.float32).unsqueeze(1)  # [T,C]
    return SparseTensor(feats=feats, coords=coords)


def _run_backward(
    stack: Encoder | Decoder,
    sample: SparseTensor,
    rng_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one stack from an exact RNG state and return observable semantics."""
    input_feats = sample.feats.detach().clone().requires_grad_()  # [T,C]
    stack_input = SparseTensor(feats=input_feats, coords=sample.coords.clone())  # [B,*S,C]
    torch.set_rng_state(rng_state.clone())  # [R]
    stack_output, _ = stack(stack_input)  # [B,*S,C]
    loss = stack_output.feats.square().sum()  # []
    loss.backward()
    assert input_feats.grad is not None
    return (
        stack_output.feats.detach(),
        loss.detach(),
        input_feats.grad.detach(),
        torch.get_rng_state().clone(),
    )


def _assert_parameter_grads_exact(actual: torch.nn.Module, expected: torch.nn.Module) -> None:
    """Require an identical gradient value and ``None`` mask for every parameter."""
    for (actual_name, actual_param), (expected_name, expected_param) in zip(
        actual.named_parameters(),
        expected.named_parameters(),
        strict=True,
    ):
        assert actual_name == expected_name
        assert (actual_param.grad is None) == (expected_param.grad is None), actual_name
        if expected_param.grad is not None:
            assert actual_param.grad is not None
            assert torch.equal(actual_param.grad, expected_param.grad), actual_name


@pytest.mark.parametrize("stack_kind", ["encoder", "decoder"])
@pytest.mark.parametrize("dense_train_backend", ["disabled", "varlen", "batched"])
@pytest.mark.parametrize("checkpoint_group_size", [2, 4])
def test_grouped_checkpoints_preserve_exact_output_gradients_and_rng(
    monkeypatch: pytest.MonkeyPatch,
    stack_kind: str,
    dense_train_backend: str,
    checkpoint_group_size: int,
) -> None:
    """Grouped blocks must be bit-exact to per-block non-reentrant checkpoints."""
    if dense_train_backend == "batched":
        import cosmos_framework.model.tokenizer.visual.uniae.models.dense_backends as dense_backends

        def _stochastic_batched_block(
            block: torch.nn.Module,
            feats: torch.Tensor,
            cu_seqlens_q: torch.Tensor | None = None,
            max_q_seqlen: int | None = None,
            q_freqs_cis: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del cu_seqlens_q, max_q_seqlen, q_freqs_cis
            dropped_feats = F.dropout(feats, p=0.25, training=block.training)  # [B,S,C]
            return feats + block.mlp.forward_tensor(dropped_feats)  # [B,S,C]

        monkeypatch.setattr(dense_backends, "run_batched_block", _stochastic_batched_block)

    torch.manual_seed(11)
    reference = _build_stochastic_stack(
        stack_kind=stack_kind,
        dense_train_backend=dense_train_backend,
        checkpoint_group_size=1,
    )
    candidate = _build_stochastic_stack(
        stack_kind=stack_kind,
        dense_train_backend=dense_train_backend,
        checkpoint_group_size=checkpoint_group_size,
    )
    candidate.load_state_dict(deepcopy(reference.state_dict()), strict=True)
    sample = _make_sample()
    torch.manual_seed(29)
    initial_rng_state = torch.get_rng_state().clone()  # [R]

    original_checkpoint = torch.utils.checkpoint.checkpoint
    checkpoint_calls = 0

    def _counting_checkpoint(function: object, *args: object, **kwargs: object) -> object:
        nonlocal checkpoint_calls
        checkpoint_calls += 1
        assert callable(function)
        assert kwargs["preserve_rng_state"] is True
        assert kwargs["use_reentrant"] is False
        return original_checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _counting_checkpoint)
    reference_result = _run_backward(reference, sample, initial_rng_state)  # [T,C], [], [T,C], [R]
    assert checkpoint_calls == 4
    checkpoint_calls = 0
    candidate_result = _run_backward(candidate, sample, initial_rng_state)  # [T,C], [], [T,C], [R]

    assert checkpoint_calls == (4 + checkpoint_group_size - 1) // checkpoint_group_size
    for candidate_tensor, reference_tensor in zip(candidate_result, reference_result, strict=True):
        assert torch.equal(candidate_tensor, reference_tensor)
    _assert_parameter_grads_exact(candidate, reference)


def test_partial_checkpoint_group_preserves_exact_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    """A final short group must match five per-block sparse checkpoints exactly."""
    torch.manual_seed(31)
    reference = _build_stochastic_stack(
        stack_kind="encoder",
        dense_train_backend="disabled",
        checkpoint_group_size=1,
        num_blocks=5,
    )
    candidate = _build_stochastic_stack(
        stack_kind="encoder",
        dense_train_backend="disabled",
        checkpoint_group_size=4,
        num_blocks=5,
    )
    candidate.load_state_dict(deepcopy(reference.state_dict()), strict=True)
    sample = _make_sample()
    torch.manual_seed(37)
    initial_rng_state = torch.get_rng_state().clone()  # [R]
    original_checkpoint = torch.utils.checkpoint.checkpoint
    checkpoint_calls = 0

    def _counting_checkpoint(function: object, *args: object, **kwargs: object) -> object:
        nonlocal checkpoint_calls
        checkpoint_calls += 1
        assert callable(function)
        return original_checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _counting_checkpoint)
    reference_result = _run_backward(reference, sample, initial_rng_state)
    assert checkpoint_calls == 5
    checkpoint_calls = 0
    candidate_result = _run_backward(candidate, sample, initial_rng_state)
    assert checkpoint_calls == 2

    for candidate_tensor, reference_tensor in zip(candidate_result, reference_result, strict=True):
        assert torch.equal(candidate_tensor, reference_tensor)
    _assert_parameter_grads_exact(candidate, reference)


def test_grouping_falls_back_for_hidden_state_and_incompatible_runtime_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Intermediate-state and incompatible consumers retain per-block checkpoints."""
    original_checkpoint = torch.utils.checkpoint.checkpoint
    checkpoint_calls = 0

    def _counting_checkpoint(function: object, *args: object, **kwargs: object) -> object:
        nonlocal checkpoint_calls
        checkpoint_calls += 1
        assert callable(function)
        return original_checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _counting_checkpoint)
    sample = _make_sample()
    stack = _build_stochastic_stack(
        stack_kind="encoder",
        dense_train_backend="disabled",
        checkpoint_group_size=2,
    )
    _, hidden_states, _ = SparseTransformerBase.forward(stack, sample, collect_hidden_states=True)

    assert hidden_states is not None
    assert len(hidden_states) == 5
    assert checkpoint_calls == 4
    assert not stack._can_use_grouped_checkpointing(
        hidden_states=None,
        kv_cache_size=2,
        temporal_causal_mask=False,
    )
    assert not stack._can_use_grouped_checkpointing(
        hidden_states=None,
        kv_cache_size=None,
        temporal_causal_mask=True,
    )
    stack.blocks[0].multiscale = {"factor": [1, 1, 1], "channel_duplication": 1}
    assert not stack._can_use_grouped_checkpointing(
        hidden_states=None,
        kv_cache_size=None,
        temporal_causal_mask=False,
    )
    stack.blocks[0].multiscale = None
    stack.blocks[0].use_checkpoint = False
    assert not stack._can_use_grouped_checkpointing(
        hidden_states=None,
        kv_cache_size=None,
        temporal_causal_mask=False,
    )
    stack.blocks[0].use_checkpoint = True
    stack.eval()
    assert not stack._can_use_grouped_checkpointing(
        hidden_states=None,
        kv_cache_size=None,
        temporal_causal_mask=False,
    )


@pytest.mark.parametrize("invalid_group_size", [True, False, 0, -1, 1.5, "4", None])
def test_grouped_checkpoint_configuration_rejects_invalid_values(invalid_group_size: object) -> None:
    """Public model entry points must fail closed on non-positive integers."""
    with pytest.raises(ValueError, match="checkpoint_group_size must be a positive integer"):
        Encoder(
            in_channels=1,
            model_channels=1,
            num_blocks=1,
            num_heads=1,
            checkpoint_group_size=cast(Any, invalid_group_size),
        )


def test_grouped_checkpoint_configuration_is_default_off_and_reaches_both_stacks() -> None:
    """Exported defaults are one and explicit values reach encoder and decoder."""
    config = AutoencoderKLConfig()
    assert config.encoder_checkpoint_group_size == 1
    assert config.decoder_checkpoint_group_size == 1

    model = AutoencoderKL(
        patch_size=(1, 1, 1),
        in_channels=1,
        out_channels=1,
        latent_channels=1,
        encoder_model_channels=2,
        encoder_num_blocks=2,
        encoder_num_heads=1,
        encoder_mlp_channels=4,
        encoder_pe_mode="ape",
        encoder_qk_rms_norm=False,
        decoder_model_channels=2,
        decoder_num_blocks=2,
        decoder_num_heads=1,
        decoder_mlp_channels=4,
        decoder_pe_mode="ape",
        decoder_qk_rms_norm=False,
        pretrained_model_name=None,
        encoder_checkpoint_group_size=2,
        decoder_checkpoint_group_size=3,
    )

    assert model.encoder_checkpoint_group_size == 2
    assert model.decoder_checkpoint_group_size == 3
    assert model.encoder.checkpoint_group_size == 2
    assert model.decoder.checkpoint_group_size == 3
    assert "encoder_checkpoint_group_size" not in model.state_dict()
    assert "decoder_checkpoint_group_size" not in model.state_dict()
