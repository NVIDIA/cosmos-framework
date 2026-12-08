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

"""CUDA exactness gates for vision MLP-only activation checkpoints."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformer_engine", reason="Transformer Engine is required for GPU checkpoint scope tests")

from cosmos_framework.trainer.optimization.tokenizer.fused_adam import (  # noqa: I001 - preserve source optimizer import order
    FusedAdam,
)
from cosmos_framework.compatibility.diffusers.uniae import AutoencoderKL
from cosmos_framework.model.tokenizer.visual.uniae.models import dense_backends, sparse_autoencoder
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks import (
    SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER,
    SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY,
    SparseTransformerBlock,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
    SparseTransformerBase,
)

pytestmark = [
    pytest.mark.L1,
    pytest.mark.GPU,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for vision checkpoint validation"),
]


@dataclass(frozen=True)
class _CudaScopeRun:
    """State captured from one BF16 checkpoint-scope optimizer step."""

    output: torch.Tensor  # [*B,T,C]
    loss: torch.Tensor  # []
    input_gradient: torch.Tensor  # [*B,T,C]
    parameter_gradients: dict[str, torch.Tensor]
    updated_parameters: dict[str, torch.Tensor]
    optimizer_state: dict[str, dict[str, torch.Tensor]]
    cpu_rng_state: torch.Tensor  # [R_cpu]
    cuda_rng_state: torch.Tensor  # [R_cuda]
    optimizer_step: int


def _build_cuda_block(scope: str, *, use_rope: bool = False) -> SparseTransformerBlock:
    """Build one BF16 production block with the selected checkpoint scope."""
    block = SparseTransformerBlock(
        channels=64,
        num_heads=2,
        mlp_channels=128,
        use_checkpoint=True,
        use_rope=use_rope,
        qk_rms_norm=False,
        use_bias=True,
        use_rms_norm=False,
        gradient_checkpoint_scope=scope,
    ).to(device="cuda", dtype=torch.bfloat16)
    block.train()
    return block


def _build_dynamic_cuda_autoencoder() -> AutoencoderKL:
    """Build a small production-backend autoencoder with the C073 token gate."""
    model = AutoencoderKL(
        patch_size=(1, 1, 1),
        in_channels=64,
        out_channels=64,
        latent_channels=16,
        encoder_model_channels=64,
        encoder_num_blocks=2,
        encoder_num_heads=2,
        encoder_mlp_channels=128,
        encoder_pe_mode="joint",
        encoder_qk_rms_norm=False,
        encoder_use_bias=True,
        encoder_use_rms_norm=True,
        decoder_model_channels=64,
        decoder_num_blocks=1,
        decoder_num_heads=2,
        decoder_mlp_channels=128,
        decoder_pe_mode="joint",
        decoder_qk_rms_norm=True,
        pretrained_model_name=None,
        use_checkpoint=True,
        encoder_use_checkpoint=True,
        encoder_checkpoint_group_size=4,
        encoder_gradient_checkpoint_scope=SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER,
        encoder_mlp_only_checkpoint_max_tokens=256,
        encoder_dense_train_backend="auto",
        use_ragged_varlen_train_path=True,
    ).to(device="cuda", dtype=torch.bfloat16)
    model.train()
    return model


def _make_ragged_cuda_input(lengths: list[int]) -> SparseTensor:
    """Build one nonuniform sparse batch that selects the production varlen path."""
    layout: list[slice] = []
    coords_list: list[list[int]] = []
    offset = 0
    for batch_index, sequence_length in enumerate(lengths):
        coords_list.extend(
            [
                [batch_index, token_index // 64, (token_index // 8) % 8, token_index % 8, 0]
                for token_index in range(sequence_length)
            ]
        )
        layout.append(slice(offset, offset + sequence_length))
        offset += sequence_length
    feats = torch.randn(offset, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)  # [T,C]
    coords = torch.tensor(coords_list, device="cuda", dtype=torch.int32)  # [T,5]
    return SparseTensor(
        feats=feats,
        coords=coords,
        shape=torch.Size([len(layout), 64]),
        layout=layout,
        has_special_tokens=False,
    )  # [B,*S,C]


def _capture_optimizer_step(
    *,
    block: torch.nn.Module,
    output: torch.Tensor,  # [*B,T,C]
    input_feats: torch.Tensor,  # [*B,T,C]
    optimizer: FusedAdam,
) -> _CudaScopeRun:
    """Backpropagate and capture every observable optimizer-step tensor."""
    loss = output.float().square().mean()  # []
    loss.backward()
    assert input_feats.grad is not None
    parameter_gradients: dict[str, torch.Tensor] = {}
    for name, parameter in block.named_parameters():
        assert parameter.grad is not None, name
        parameter_gradients[name] = parameter.grad.detach().clone()  # [*P]
    cpu_rng_state = torch.get_rng_state().clone()  # [R_cpu]
    cuda_rng_state = torch.cuda.get_rng_state(device=input_feats.device).clone()  # [R_cuda]
    optimizer.step()
    updated_parameters = {name: parameter.detach().clone() for name, parameter in block.named_parameters()}
    optimizer_state: dict[str, dict[str, torch.Tensor]] = {}
    for name, parameter in block.named_parameters():
        optimizer_state[name] = {
            state_name: state_tensor.detach().clone()  # [*P]
            for state_name, state_tensor in optimizer.state[parameter].items()
            if isinstance(state_tensor, torch.Tensor)
        }
    optimizer_step = optimizer.param_groups[0]["step"]
    if isinstance(optimizer_step, torch.Tensor):
        optimizer_step = int(optimizer_step.item())
    return _CudaScopeRun(
        output=output.detach().clone(),  # [*B,T,C]
        loss=loss.detach().clone(),  # []
        input_gradient=input_feats.grad.detach().clone(),  # [*B,T,C]
        parameter_gradients=parameter_gradients,
        updated_parameters=updated_parameters,
        optimizer_state=optimizer_state,
        cpu_rng_state=cpu_rng_state,
        cuda_rng_state=cuda_rng_state,
        optimizer_step=int(optimizer_step),
    )


def _run_ragged_stack(
    stack: SparseTransformerBase,
    base_feats: torch.Tensor,  # [T,C]
    coords: torch.Tensor,  # [T,5]
    layout: list[slice],
    *,
    seed: int,
) -> tuple[_CudaScopeRun, int]:
    """Run one production-like ragged vision stack through FusedAdam."""
    optimizer = FusedAdam(stack.parameters(), lr=1.0e-4, weight_decay=0.01)
    input_feats = base_feats.detach().clone().requires_grad_(True)  # [T,C]
    sparse_input = SparseTensor(
        feats=input_feats,
        coords=coords,
        shape=torch.Size([len(layout), base_feats.shape[-1]]),
        layout=layout,
        has_special_tokens=False,
    )
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats(device=input_feats.device)
    output = stack(sparse_input, collect_hidden_states=False)[0].feats  # [T,C]
    result = _capture_optimizer_step(
        block=stack,
        output=output,
        input_feats=input_feats,
        optimizer=optimizer,
    )
    torch.cuda.synchronize(device=input_feats.device)
    peak_allocated = torch.cuda.max_memory_allocated(device=input_feats.device)
    return result, peak_allocated


def _run_sparse_scope(
    block: SparseTransformerBlock,
    base_feats: torch.Tensor,  # [T,C]
    coords: torch.Tensor,  # [T,4]
    *,
    seed: int,
) -> _CudaScopeRun:
    """Run one stochastic sparse block through FusedAdam."""
    optimizer = FusedAdam(block.parameters(), lr=1.0e-4, weight_decay=0.01)
    input_feats = base_feats.detach().clone().requires_grad_(True)  # [T,C]
    sparse_input = SparseTensor(feats=input_feats, coords=coords)  # [B,*S,C]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    output = block.forward_no_cache(sparse_input).feats  # [T,C]
    return _capture_optimizer_step(
        block=block,
        output=output,
        input_feats=input_feats,
        optimizer=optimizer,
    )


def _run_batched_scope(
    block: SparseTransformerBlock,
    base_feats: torch.Tensor,  # [B,T,C]
    *,
    seed: int,
) -> _CudaScopeRun:
    """Run one real dense-attention block through FusedAdam."""
    optimizer = FusedAdam(block.parameters(), lr=1.0e-4, weight_decay=0.01)
    input_feats = base_feats.detach().clone().requires_grad_(True)  # [B,T,C]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    output = dense_backends.run_batched_block_stack(
        torch.nn.ModuleList([block]),
        input_feats,
        checkpoint_group_size=4,
    )  # [B,T,C]
    return _capture_optimizer_step(
        block=block,
        output=output,
        input_feats=input_feats,
        optimizer=optimizer,
    )


def _run_varlen_scope(
    block: SparseTransformerBlock,
    base_feats: torch.Tensor,  # [B,T,C]
    coords: torch.Tensor,  # [B*T,3]
    *,
    seed: int,
) -> _CudaScopeRun:
    """Run one real tensor-varlen attention block with RoPE through FusedAdam."""
    optimizer = FusedAdam(block.parameters(), lr=1.0e-4, weight_decay=0.01)
    input_feats = base_feats.detach().clone().requires_grad_(True)  # [B,T,C]
    batch_size, sequence_length, _hidden_size = input_feats.shape
    cu_seqlens = torch.arange(  # [B+1]
        0,
        (batch_size + 1) * sequence_length,
        sequence_length,
        device=input_feats.device,
        dtype=torch.int32,
    )
    q_freqs_cis = block.attn.rope.compute_freqs_cis(  # [B*T,D_rope]
        coords,
        has_special_tokens=False,
    )
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    output = dense_backends.run_varlen_block_stack(  # [B,T,C]
        torch.nn.ModuleList([block]),
        input_feats,
        q_seqlen=[sequence_length] * batch_size,
        cu_seqlens_q=cu_seqlens,
        max_q_seqlen=sequence_length,
        q_freqs_cis=q_freqs_cis,
        checkpoint_group_size=4,
    )
    return _capture_optimizer_step(
        block=block,
        output=output,
        input_feats=input_feats,
        optimizer=optimizer,
    )


def _assert_cuda_runs_exact(candidate: _CudaScopeRun, control: _CudaScopeRun) -> None:
    """Require exact gradients, RNG, updated parameters, and optimizer state."""
    assert torch.equal(candidate.output, control.output)
    assert torch.equal(candidate.loss, control.loss)
    assert torch.equal(candidate.input_gradient, control.input_gradient)
    assert torch.equal(candidate.cpu_rng_state, control.cpu_rng_state)
    assert torch.equal(candidate.cuda_rng_state, control.cuda_rng_state)
    assert candidate.optimizer_step == control.optimizer_step == 1
    assert candidate.parameter_gradients.keys() == control.parameter_gradients.keys()
    assert candidate.updated_parameters.keys() == control.updated_parameters.keys()
    assert candidate.optimizer_state.keys() == control.optimizer_state.keys()
    for name in control.parameter_gradients:
        assert torch.equal(candidate.parameter_gradients[name], control.parameter_gradients[name]), name
        assert torch.equal(candidate.updated_parameters[name], control.updated_parameters[name]), name
        assert candidate.optimizer_state[name].keys() == control.optimizer_state[name].keys()
        for state_name in control.optimizer_state[name]:
            assert torch.equal(
                candidate.optimizer_state[name][state_name],
                control.optimizer_state[name][state_name],
            ), f"{name}.{state_name}"


def _assert_cuda_run_finite(run: _CudaScopeRun) -> None:
    """Require every floating-point result and optimizer tensor to be finite."""
    assert torch.isfinite(run.output).all()
    assert torch.isfinite(run.loss).all()
    assert torch.isfinite(run.input_gradient).all()
    assert all(torch.isfinite(value).all() for value in run.parameter_gradients.values())
    assert all(torch.isfinite(value).all() for value in run.updated_parameters.values())
    assert all(
        torch.isfinite(value).all()
        for parameter_state in run.optimizer_state.values()
        for value in parameter_state.values()
    )


def test_sparse_mlp_only_checkpoint_preserves_cuda_rng_and_fused_adam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opaque sparse inputs must preserve CUDA dropout RNG and the exact update."""
    import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

    def _reference_sparse_attention(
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

    monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _reference_sparse_attention)
    torch.manual_seed(41)
    torch.cuda.manual_seed_all(41)
    control_block = _build_cuda_block(SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER)
    candidate_block = _build_cuda_block(SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY)
    candidate_block.load_state_dict(deepcopy(control_block.state_dict()), strict=True)

    for block in (control_block, candidate_block):
        original_forward = block.mlp.forward

        def _stochastic_forward(
            sparse_input: SparseTensor,  # [B,*S,C]
            *,
            forward: object = original_forward,
        ) -> SparseTensor:
            dropped_feats = F.dropout(sparse_input.feats, p=0.25, training=True)  # [T,C]
            return forward(sparse_input.replace(dropped_feats))  # type: ignore[operator,return-value]

        block.mlp.forward = _stochastic_forward  # type: ignore[method-assign]

    base_feats = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)  # [T,C]
    coords = torch.tensor(
        [[0, 0, token_index, 0] for token_index in range(128)],
        device="cuda",
        dtype=torch.int32,
    )  # [T,4]
    control = _run_sparse_scope(control_block, base_feats, coords, seed=73)
    candidate = _run_sparse_scope(candidate_block, base_feats, coords, seed=73)

    _assert_cuda_runs_exact(candidate, control)


def test_batched_mlp_only_checkpoint_matches_real_cuda_attention_update() -> None:
    """The active dense-batched path must preserve one real BF16 attention update."""
    torch.manual_seed(47)
    torch.cuda.manual_seed_all(47)
    control_block = _build_cuda_block(SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER)
    candidate_block = _build_cuda_block(SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY)
    candidate_block.load_state_dict(deepcopy(control_block.state_dict()), strict=True)
    base_feats = torch.randn(2, 128, 64, device="cuda", dtype=torch.bfloat16)  # [B,T,C]

    control = _run_batched_scope(control_block, base_feats, seed=83)
    candidate = _run_batched_scope(candidate_block, base_feats, seed=83)

    _assert_cuda_runs_exact(candidate, control)


def test_varlen_mlp_only_checkpoint_matches_real_cuda_rope_attention_update() -> None:
    """The active S4 tensor-varlen path must preserve one exact BF16 optimizer update."""
    torch.manual_seed(53)
    torch.cuda.manual_seed_all(53)
    control_block = _build_cuda_block(SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER, use_rope=True)
    candidate_block = _build_cuda_block(SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY, use_rope=True)
    candidate_block.load_state_dict(deepcopy(control_block.state_dict()), strict=True)
    batch_size = 2
    sequence_length = 128
    base_feats = torch.randn(  # [B,T,C]
        batch_size,
        sequence_length,
        64,
        device="cuda",
        dtype=torch.bfloat16,
    )
    coords = torch.tensor(  # [B*T,3]
        [[0, token_index // 16, token_index % 16] for _ in range(batch_size) for token_index in range(sequence_length)],
        device="cuda",
        dtype=torch.int32,
    )

    control = _run_varlen_scope(control_block, base_feats, coords, seed=89)
    candidate = _run_varlen_scope(candidate_block, base_feats, coords, seed=89)

    _assert_cuda_runs_exact(candidate, control)
    _assert_cuda_run_finite(control)
    _assert_cuda_run_finite(candidate)


def test_autoencoder_token_gate_switches_sequential_cuda_ragged_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C073 must switch and restore scopes across real production-backend calls."""
    model = _build_dynamic_cuda_autoencoder()
    observed_scopes: list[str] = []
    varlen_call_count = 0
    original_varlen = sparse_autoencoder.run_varlen_block_stack

    def _record_scope(
        module: torch.nn.Module,
        args: tuple[Any, ...],
    ) -> None:
        del args
        observed_scopes.append(str(module.gradient_checkpoint_scope))

    def _record_varlen(*args: Any, **kwargs: Any) -> torch.Tensor:  # returns [T,C] or [B,T,C]
        nonlocal varlen_call_count
        varlen_call_count += 1
        return original_varlen(*args, **kwargs)  # [T,C] or [B,T,C]

    hook = model.encoder.register_forward_pre_hook(_record_scope)
    monkeypatch.setattr(sparse_autoencoder, "run_varlen_block_stack", _record_varlen)
    try:
        qualifying_input = _make_ragged_cuda_input([129, 65])  # [B,*S,C]
        qualifying_output, _ = model._run_main_encoder(qualifying_input)  # [B,*S,D], cache
        qualifying_loss = qualifying_output.feats.float().square().mean()  # []
        qualifying_loss.backward()
        assert qualifying_input.feats.grad is not None
        assert torch.isfinite(qualifying_input.feats.grad).all()
        assert model.encoder.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
        assert all(
            block.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
            for block in model.encoder.blocks
        )

        model.zero_grad(set_to_none=True)
        nonqualifying_input = _make_ragged_cuda_input([257, 129])  # [B,*S,C]
        nonqualifying_output, _ = model._run_main_encoder(nonqualifying_input)  # [B,*S,D], cache
        nonqualifying_loss = nonqualifying_output.feats.float().square().mean()  # []
        nonqualifying_loss.backward()
        assert nonqualifying_input.feats.grad is not None
        assert torch.isfinite(nonqualifying_input.feats.grad).all()
    finally:
        hook.remove()

    assert observed_scopes == [
        SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY,
        SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER,
    ]
    assert varlen_call_count == 2
    assert model.encoder.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.encoder.blocks.parameters()
    )


@pytest.mark.parametrize(
    ("scope", "num_blocks", "qk_rms_norm", "use_rms_norm"),
    [
        (SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY, 3, False, False),
        (SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER, 5, True, True),
    ],
)
def test_ragged_varlen_admission_matches_real_cuda_fused_adam_update(
    scope: str,
    num_blocks: int,
    qk_rms_norm: bool,
    use_rms_norm: bool,
) -> None:
    """C037 must preserve encoder- and decoder-style ragged BF16 updates."""
    torch.manual_seed(97)
    torch.cuda.manual_seed_all(97)
    control_stack = SparseTransformerBase(
        in_channels=64,
        model_channels=64,
        num_blocks=num_blocks,
        num_heads=2,
        mlp_channels=128,
        pe_mode="joint",
        use_checkpoint=True,
        qk_rms_norm=qk_rms_norm,
        use_bias=True,
        use_rms_norm=use_rms_norm,
        dense_train_backend="varlen",
        use_ragged_varlen_train_path=False,
        checkpoint_group_size=4,
        gradient_checkpoint_scope=scope,
    ).to(device="cuda", dtype=torch.bfloat16)
    candidate_stack = deepcopy(control_stack)
    candidate_stack.use_ragged_varlen_train_path = True
    control_stack.train()
    candidate_stack.train()

    lengths = [257, 129, 65]
    layout: list[slice] = []
    coords_list: list[list[int]] = []
    offset = 0
    for batch_index, sequence_length in enumerate(lengths):
        coords_list.extend(
            [
                [batch_index, token_index // 64, (token_index // 8) % 8, token_index % 8, 0]
                for token_index in range(sequence_length)
            ]
        )
        layout.append(slice(offset, offset + sequence_length))
        offset += sequence_length
    coords = torch.tensor(coords_list, device="cuda", dtype=torch.int32)  # [T,5]
    base_feats = torch.randn(sum(lengths), 64, device="cuda", dtype=torch.bfloat16)  # [T,C]

    control, control_peak_allocated = _run_ragged_stack(
        control_stack,
        base_feats,
        coords,
        layout,
        seed=101,
    )
    candidate, candidate_peak_allocated = _run_ragged_stack(
        candidate_stack,
        base_feats,
        coords,
        layout,
        seed=101,
    )

    _assert_cuda_runs_exact(candidate, control)
    _assert_cuda_run_finite(control)
    _assert_cuda_run_finite(candidate)
    assert candidate_peak_allocated <= control_peak_allocated + 64 * 1024**2


def test_batched_mlp_only_checkpoint_compiles_and_backpropagates() -> None:
    """The active MLP-only batched path must survive a compiled forward/backward."""
    if not hasattr(torch, "compile"):
        pytest.skip("torch.compile is unavailable in this PyTorch build.")
    block = _build_cuda_block(SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY)
    blocks = torch.nn.ModuleList([block])

    def _forward(input_feats: torch.Tensor) -> torch.Tensor:  # input_feats: [B,T,C]
        return dense_backends.run_batched_block_stack(
            blocks,
            input_feats,
            checkpoint_group_size=4,
        )  # [B,T,C]

    compiled_forward = torch.compile(_forward, backend="eager", fullgraph=False)
    input_feats = torch.randn(2, 128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)  # [B,T,C]
    output = compiled_forward(input_feats)  # [B,T,C]
    loss = output.float().square().mean()  # []
    loss.backward()

    assert input_feats.grad is not None
    assert torch.isfinite(output).all()
    assert torch.isfinite(input_feats.grad).all()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in block.parameters())
