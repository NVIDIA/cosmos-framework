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

"""Exactness and fail-closed tests for vision MLP-only activation checkpoints."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal, cast

import pytest
import torch
import torch.nn.functional as F

from cosmos_framework.compatibility.diffusers.uniae import AutoencoderKL
from cosmos_framework.model.tokenizer.visual.uniae.models import dense_backends, sparse_autoencoder
from cosmos_framework.model.tokenizer.visual.uniae.models.modules import sparse_cat
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks import (
    SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER,
    SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY,
    SparseTransformerBlock,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import AutoencoderKLConfig
from cosmos_framework.runtime.manifests.tokenizer_uniae import Encoder

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_CheckpointPath = Literal["sparse", "varlen", "batched"]


@dataclass(frozen=True)
class _ScopeRun:
    """Observable state from one checkpoint-scope forward and backward."""

    output: torch.Tensor  # [T,C]
    loss: torch.Tensor  # []
    input_gradient: torch.Tensor  # [T,C]
    parameter_gradients: dict[str, torch.Tensor | None]
    cpu_rng_state: torch.Tensor  # [R]
    attention_calls: int
    mlp_calls: int


@dataclass(frozen=True)
class _AdaptiveDecoderRun:
    """Observable state from the adaptive-LCR-style decoder traversal."""

    output: torch.Tensor  # [T,Cout]
    reconstruction_probe_gradient: torch.Tensor  # [2L,D]
    lcr_probe_gradient: torch.Tensor  # [2L,D]
    adaptive_ratio: torch.Tensor  # []
    source_gradient: torch.Tensor  # [T,D]
    projection_gradient: torch.Tensor  # [2L,D]
    decoder_parameter_gradients: dict[str, torch.Tensor | None]
    cpu_rng_state: torch.Tensor  # [R]
    attention_calls: int
    mlp_calls: int


def _build_block(scope: str) -> SparseTransformerBlock:
    """Build one small production block with a selected checkpoint boundary."""
    block = SparseTransformerBlock(
        channels=4,
        num_heads=2,
        mlp_channels=8,
        use_checkpoint=True,
        use_rope=False,
        qk_rms_norm=False,
        use_bias=True,
        use_rms_norm=False,
        gradient_checkpoint_scope=scope,
    )
    block.train()
    return block


def _make_sparse_sample(feats: torch.Tensor) -> SparseTensor:  # feats: [T,C]
    """Wrap flat features in one image-like sparse sample."""
    coords = torch.tensor(  # [T,4]
        [[0, 0, token_index, 0] for token_index in range(feats.shape[0])],
        dtype=torch.int32,
        device=feats.device,
    )
    return SparseTensor(feats=feats, coords=coords)  # [B,*S,C]


def _build_autoencoder(
    *,
    encoder_gradient_checkpoint_scope: Literal["full_layer", "mlp_only"] = (
        SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
    ),
    encoder_mlp_only_checkpoint_max_tokens: int | None = None,
    encoder_use_checkpoint: bool | None = None,
    decoder_use_checkpoint: bool | None = None,
    decoder_dense_train_backend: Literal["disabled", "varlen", "batched", "auto"] = "disabled",
    decoder_no_checkpoint_max_tokens: int | None = None,
    decoder_temporal_mode: Literal["bidirectional", "causal_mask", "causal"] = "bidirectional",
    decoder_multiscale: dict[int, dict[str, Any]] | None = None,
    use_decoder: bool = True,
    use_ragged_varlen_train_path: bool = False,
    decoder_use_zero_input_register_token: bool = False,
    use_checkpoint: bool = True,
    freeze_encoder: bool = False,
) -> AutoencoderKL:
    """Build a small autoencoder for call-local checkpoint-scope tests."""
    return AutoencoderKL(
        patch_size=(1, 1, 1),
        in_channels=1,
        out_channels=1,
        latent_channels=1,
        encoder_model_channels=4,
        encoder_num_blocks=2,
        encoder_num_heads=1,
        encoder_mlp_channels=8,
        encoder_pe_mode="ape",
        encoder_qk_rms_norm=False,
        decoder_model_channels=4,
        decoder_num_blocks=1,
        decoder_num_heads=1,
        decoder_mlp_channels=8,
        decoder_pe_mode="ape",
        decoder_qk_rms_norm=False,
        pretrained_model_name=None,
        use_checkpoint=use_checkpoint,
        encoder_use_checkpoint=encoder_use_checkpoint,
        decoder_use_checkpoint=decoder_use_checkpoint,
        encoder_checkpoint_group_size=4,
        encoder_gradient_checkpoint_scope=encoder_gradient_checkpoint_scope,
        encoder_mlp_only_checkpoint_max_tokens=encoder_mlp_only_checkpoint_max_tokens,
        decoder_checkpoint_group_size=4,
        decoder_dense_train_backend=decoder_dense_train_backend,
        decoder_no_checkpoint_max_tokens=decoder_no_checkpoint_max_tokens,
        decoder_temporal_mode=decoder_temporal_mode,
        decoder_multiscale=decoder_multiscale,
        use_ragged_varlen_train_path=use_ragged_varlen_train_path,
        decoder_use_zero_input_register_token=decoder_use_zero_input_register_token,
        use_decoder=use_decoder,
        freeze_encoder=freeze_encoder,
    )


def _install_attention_counter(
    monkeypatch: pytest.MonkeyPatch,
    *,
    path: _CheckpointPath,
    counts: dict[str, int],
) -> None:
    """Install a differentiable attention kernel that records replay count."""
    if path == "sparse":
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
            counts["attention"] += 1
            output = q.feats + 0.25 * k.feats + 0.5 * v.feats  # [T,H,D]
            return q.replace(output)  # [B,*S,H,D]

        monkeypatch.setattr(attention_modules, "sparse_scaled_dot_product_attention", _sparse_attention)
        return

    if path == "varlen":
        import cosmos_framework.model.tokenizer.visual.uniae.models.modules.attention.modules as attention_modules

        def _varlen_attention(
            q: torch.Tensor,  # [T,H,D]
            k: torch.Tensor,  # [T,H,D]
            v: torch.Tensor,  # [T,H,D]
            cu_seqlens_q: torch.Tensor,  # [B+1]
            cu_seqlens_kv: torch.Tensor,  # [B+1]
            max_q_seqlen: int,
            max_kv_seqlen: int,
        ) -> torch.Tensor:
            del cu_seqlens_q, cu_seqlens_kv, max_q_seqlen, max_kv_seqlen
            counts["attention"] += 1
            return q + 0.25 * k + 0.5 * v  # [T,H,D]

        monkeypatch.setattr(attention_modules, "tensor_varlen_scaled_dot_product_attention", _varlen_attention)
        return

    if path == "batched":

        def _batched_attention(
            q: torch.Tensor,  # [B,S,H,D]
            k: torch.Tensor,  # [B,S,H,D]
            v: torch.Tensor,  # [B,S,H,D]
            cu_seqlens_q: torch.Tensor | None = None,  # [B+1]
            cu_seqlens_kv: torch.Tensor | None = None,  # [B+1]
            max_q_seqlen: int | None = None,
            max_kv_seqlen: int | None = None,
        ) -> torch.Tensor:
            del cu_seqlens_q, cu_seqlens_kv, max_q_seqlen, max_kv_seqlen
            counts["attention"] += 1
            return q + 0.25 * k + 0.5 * v  # [B,S,H,D]

        monkeypatch.setattr(dense_backends, "tensor_dense_scaled_dot_product_attention", _batched_attention)
        return

    raise ValueError(f"Unsupported checkpoint test path: {path!r}.")


def _instrument_stochastic_mlp(block: SparseTransformerBlock, counts: dict[str, int]) -> None:
    """Add CPU dropout before the real MLP and record each forward or replay."""
    original_sparse_forward = block.mlp.forward
    original_tensor_forward = block.mlp.forward_tensor

    def _sparse_forward(x: SparseTensor) -> SparseTensor:  # x: [B,*S,C]
        counts["mlp"] += 1
        dropped_feats = F.dropout(x.feats, p=0.25, training=block.training)  # [T,C]
        return original_sparse_forward(x.replace(dropped_feats))  # [B,*S,C]

    def _tensor_forward(feats: torch.Tensor) -> torch.Tensor:  # feats: [T,C] or [B,S,C]
        counts["mlp"] += 1
        dropped_feats = F.dropout(feats, p=0.25, training=block.training)  # [T,C] or [B,S,C]
        return original_tensor_forward(dropped_feats)  # [T,C] or [B,S,C]

    block.mlp.forward = _sparse_forward  # type: ignore[method-assign]
    block.mlp.forward_tensor = _tensor_forward  # type: ignore[method-assign]


def _run_scope(
    monkeypatch: pytest.MonkeyPatch,
    *,
    block: SparseTransformerBlock,
    path: _CheckpointPath,
    base_feats: torch.Tensor,  # [T,C]
    initial_rng_state: torch.Tensor,  # [R]
) -> _ScopeRun:
    """Run one checkpoint scope through a real block forward and backward."""
    counts = {"attention": 0, "mlp": 0}
    _install_attention_counter(monkeypatch, path=path, counts=counts)
    _instrument_stochastic_mlp(block, counts)
    input_feats = base_feats.detach().clone().requires_grad_(True)  # [T,C]
    cu_seqlens = torch.tensor([0, input_feats.shape[0]], dtype=torch.int32)  # [B+1]
    torch.set_rng_state(initial_rng_state.clone())  # [R]

    if path == "sparse":
        output = block.forward_no_cache(_make_sparse_sample(input_feats)).feats  # [T,C]
    elif path == "varlen":
        batched_feats = input_feats.unsqueeze(0)  # [B,T,C]
        output = dense_backends.run_varlen_block_stack(
            torch.nn.ModuleList([block]),
            batched_feats,
            q_seqlen=[input_feats.shape[0]],
            cu_seqlens_q=cu_seqlens,
            max_q_seqlen=input_feats.shape[0],
            checkpoint_group_size=4,
        ).squeeze(0)  # [T,C]
    elif path == "batched":
        batched_feats = input_feats.unsqueeze(0)  # [B,T,C]
        output = dense_backends.run_batched_block_stack(
            torch.nn.ModuleList([block]),
            batched_feats,
            checkpoint_group_size=4,
        ).squeeze(0)  # [T,C]
    else:
        raise ValueError(f"Unsupported checkpoint test path: {path!r}.")

    loss = output.float().square().sum()  # []
    loss.backward()
    assert input_feats.grad is not None
    parameter_gradients = {
        name: None if parameter.grad is None else parameter.grad.detach().clone()  # [*P]
        for name, parameter in block.named_parameters()
    }
    return _ScopeRun(
        output=output.detach().clone(),  # [T,C]
        loss=loss.detach().clone(),  # []
        input_gradient=input_feats.grad.detach().clone(),  # [T,C]
        parameter_gradients=parameter_gradients,
        cpu_rng_state=torch.get_rng_state().clone(),  # [R]
        attention_calls=counts["attention"],
        mlp_calls=counts["mlp"],
    )


def _run_adaptive_decoder_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    *,
    model: AutoencoderKL,
    projection: torch.nn.Linear,
    base_source: torch.Tensor,  # [T,D]
    latent_template: SparseTensor,  # [B,*S,L]
    initial_rng_state: torch.Tensor,  # [R]
) -> _AdaptiveDecoderRun:
    """Run the adaptive-LCR probes and retained-graph backward through one decoder."""
    counts = {"attention": 0, "mlp": 0}
    _install_attention_counter(monkeypatch, path="varlen", counts=counts)
    for block in model.decoder.blocks:
        _instrument_stochastic_mlp(block, counts)

    source = base_source.detach().clone().requires_grad_(True)  # [T,D]
    torch.set_rng_state(initial_rng_state.clone())  # [R]
    posterior_parameters = projection(source)  # [T,2L]
    latent = latent_template.replace(posterior_parameters[:, :1])  # [B,*S,L]
    decoded, kv_cache = model._run_main_decoder(  # [B,*S,Cout], cache
        latent,
        model.decoder,
        kv_cache=None,
        kv_cache_size=None,
        kv_cache_detach=True,
        temporal_causal_mask=False,
    )
    assert kv_cache == {}
    reconstruction_loss = decoded.feats.float().square().mean()  # []
    lcr_loss = posterior_parameters[:, :1].float().square().mean()  # []
    reconstruction_probe_gradient = torch.autograd.grad(  # [2L,D]
        reconstruction_loss,
        projection.weight,
        retain_graph=True,
    )[0]
    lcr_probe_gradient = torch.autograd.grad(  # [2L,D]
        lcr_loss,
        projection.weight,
        retain_graph=True,
    )[0]
    adaptive_ratio = (  # []
        reconstruction_probe_gradient.norm() / (lcr_probe_gradient.norm() + 1.0e-4)
    ).detach()
    total_loss = reconstruction_loss + 0.1 * adaptive_ratio * lcr_loss  # []
    total_loss.backward()
    assert source.grad is not None
    assert projection.weight.grad is not None
    decoder_parameter_gradients = {
        name: None if parameter.grad is None else parameter.grad.detach().clone()  # [*P]
        for name, parameter in model.decoder.named_parameters()
    }
    return _AdaptiveDecoderRun(
        output=decoded.feats.detach().clone(),  # [T,Cout]
        reconstruction_probe_gradient=reconstruction_probe_gradient.detach().clone(),  # [2L,D]
        lcr_probe_gradient=lcr_probe_gradient.detach().clone(),  # [2L,D]
        adaptive_ratio=adaptive_ratio.detach().clone(),  # []
        source_gradient=source.grad.detach().clone(),  # [T,D]
        projection_gradient=projection.weight.grad.detach().clone(),  # [2L,D]
        decoder_parameter_gradients=decoder_parameter_gradients,
        cpu_rng_state=torch.get_rng_state().clone(),  # [R]
        attention_calls=counts["attention"],
        mlp_calls=counts["mlp"],
    )


def _assert_scope_runs_exact(candidate: _ScopeRun, control: _ScopeRun) -> None:
    """Require bit-exact public semantics and every parameter gradient."""
    assert torch.equal(candidate.output, control.output)
    assert torch.equal(candidate.loss, control.loss)
    assert torch.equal(candidate.input_gradient, control.input_gradient)
    assert torch.equal(candidate.cpu_rng_state, control.cpu_rng_state)
    assert candidate.parameter_gradients.keys() == control.parameter_gradients.keys()
    for name, control_gradient in control.parameter_gradients.items():
        candidate_gradient = candidate.parameter_gradients[name]
        assert (candidate_gradient is None) == (control_gradient is None), name
        if control_gradient is not None:
            assert candidate_gradient is not None
            assert torch.equal(candidate_gradient, control_gradient), name


def _assert_adaptive_decoder_runs_exact(candidate: _AdaptiveDecoderRun, control: _AdaptiveDecoderRun) -> None:
    """Require exact adaptive probes, retained-graph gradients, and RNG state."""
    assert torch.equal(candidate.output, control.output)
    assert torch.equal(candidate.reconstruction_probe_gradient, control.reconstruction_probe_gradient)
    assert torch.equal(candidate.lcr_probe_gradient, control.lcr_probe_gradient)
    assert torch.equal(candidate.adaptive_ratio, control.adaptive_ratio)
    assert torch.equal(candidate.source_gradient, control.source_gradient)
    assert torch.equal(candidate.projection_gradient, control.projection_gradient)
    assert torch.equal(candidate.cpu_rng_state, control.cpu_rng_state)
    assert candidate.decoder_parameter_gradients.keys() == control.decoder_parameter_gradients.keys()
    for name, control_gradient in control.decoder_parameter_gradients.items():
        candidate_gradient = candidate.decoder_parameter_gradients[name]
        assert (candidate_gradient is None) == (control_gradient is None), name
        if control_gradient is not None:
            assert candidate_gradient is not None
            assert torch.equal(candidate_gradient, control_gradient), name


@pytest.mark.parametrize("path", ["sparse", "varlen", "batched"])
def test_mlp_only_scope_preserves_exact_semantics_and_skips_attention_replay(
    monkeypatch: pytest.MonkeyPatch,
    path: _CheckpointPath,
) -> None:
    """All active vision paths must preserve semantics while replaying only the MLP."""
    torch.manual_seed(41)
    control_block = _build_block(SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER)
    candidate_block = _build_block(SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY)
    candidate_block.load_state_dict(deepcopy(control_block.state_dict()), strict=True)
    base_feats = torch.randn(5, 4, dtype=torch.float32)  # [T,C]
    torch.manual_seed(73)
    initial_rng_state = torch.get_rng_state().clone()  # [R]

    control = _run_scope(
        monkeypatch,
        block=control_block,
        path=path,
        base_feats=base_feats,
        initial_rng_state=initial_rng_state,
    )
    candidate = _run_scope(
        monkeypatch,
        block=candidate_block,
        path=path,
        base_feats=base_feats,
        initial_rng_state=initial_rng_state,
    )

    _assert_scope_runs_exact(candidate, control)
    assert control.attention_calls == 2
    assert candidate.attention_calls == 1
    assert control.mlp_calls == candidate.mlp_calls == 2


def test_decoder_no_checkpoint_gate_preserves_adaptive_lcr_backward_and_skips_all_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An eligible decoder retains exact adaptive-LCR semantics without checkpoint replay."""
    torch.manual_seed(79)
    control_model = _build_autoencoder(
        decoder_dense_train_backend="auto",
        use_ragged_varlen_train_path=True,
        decoder_use_zero_input_register_token=True,
    )
    candidate_model = _build_autoencoder(
        decoder_dense_train_backend="auto",
        decoder_no_checkpoint_max_tokens=8,
        use_ragged_varlen_train_path=True,
        decoder_use_zero_input_register_token=True,
    )
    candidate_model.load_state_dict(deepcopy(control_model.state_dict()), strict=True)
    control_model.train()
    candidate_model.train()
    control_projection = torch.nn.Linear(3, 2, bias=False)
    candidate_projection = deepcopy(control_projection)
    base_source = torch.randn(8, 3)  # [T,D]
    latent_template = sparse_cat(  # [B,*S,L]
        [
            _make_sparse_sample(torch.zeros(5, 1)),  # [1,*S,L]
            _make_sparse_sample(torch.zeros(3, 1)),  # [1,*S,L]
        ],
        dim=0,
    )
    assert latent_template.get_batch_seq_lens() == [5, 3]
    torch.manual_seed(97)
    initial_rng_state = torch.get_rng_state().clone()  # [R]

    control = _run_adaptive_decoder_checkpoint(
        monkeypatch,
        model=control_model,
        projection=control_projection,
        base_source=base_source,
        latent_template=latent_template,
        initial_rng_state=initial_rng_state,
    )
    candidate = _run_adaptive_decoder_checkpoint(
        monkeypatch,
        model=candidate_model,
        projection=candidate_projection,
        base_source=base_source,
        latent_template=latent_template,
        initial_rng_state=initial_rng_state,
    )

    _assert_adaptive_decoder_runs_exact(candidate, control)
    assert candidate_model.decoder.use_checkpoint
    assert all(block.use_checkpoint for block in candidate_model.decoder.blocks)
    assert control.attention_calls == control.mlp_calls == 3
    assert candidate.attention_calls == candidate.mlp_calls == 1


@pytest.mark.parametrize("path", ["sparse", "varlen", "batched"])
def test_mlp_only_scope_disables_grouped_outer_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    path: _CheckpointPath,
) -> None:
    """Group size four must produce four MLP checkpoints, not one whole-stack checkpoint."""
    checkpoint_functions: list[str] = []

    def _eager_checkpoint(function: Any, *args: Any, **kwargs: Any) -> Any:
        checkpoint_functions.append(getattr(function, "__name__", function.__class__.__name__))
        assert kwargs["preserve_rng_state"] is True
        assert kwargs["use_reentrant"] is False
        return function(*args)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _eager_checkpoint)
    counts = {"attention": 0, "mlp": 0}
    _install_attention_counter(monkeypatch, path=path, counts=counts)
    blocks = torch.nn.ModuleList([_build_block(SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY) for _ in range(4)])
    feats = torch.randn(1, 5, 4, requires_grad=True)  # [B,T,C]
    cu_seqlens = torch.tensor([0, 5], dtype=torch.int32)  # [B+1]

    if path == "sparse":
        sparse = _make_sparse_sample(feats.squeeze(0))  # [B,*S,C]
        output = sparse
        for block in blocks:
            output = block.forward_no_cache(output)  # [B,*S,C]
        output_feats = output.feats  # [T,C]
    elif path == "varlen":
        output_feats = dense_backends.run_varlen_block_stack(
            blocks,
            feats,
            q_seqlen=[5],
            cu_seqlens_q=cu_seqlens,
            max_q_seqlen=5,
            checkpoint_group_size=4,
        ).squeeze(0)  # [T,C]
    elif path == "batched":
        output_feats = dense_backends.run_batched_block_stack(
            blocks,
            feats,
            checkpoint_group_size=4,
        ).squeeze(0)  # [T,C]
    else:
        raise ValueError(f"Unsupported checkpoint test path: {path!r}.")

    assert output_feats.shape == (5, 4)
    assert len(checkpoint_functions) == 4
    assert counts["attention"] == 4


@pytest.mark.parametrize(
    "invalid_scope",
    [None, True, False, 1, 1.5, [], {}, "attention_only", "MLP_ONLY"],
)
def test_vision_checkpoint_scope_rejects_invalid_values(invalid_scope: object) -> None:
    """Public block and stack constructors must reject every unsupported scope."""
    with pytest.raises(ValueError, match="[Uu]nsupported.*checkpoint.scope"):
        _build_block(cast(str, invalid_scope))
    with pytest.raises(ValueError, match="Unsupported sparse-transformer checkpoint scope"):
        Encoder(
            in_channels=1,
            model_channels=4,
            num_blocks=1,
            num_heads=1,
            use_checkpoint=True,
            gradient_checkpoint_scope=cast(Any, invalid_scope),
        )


def test_mlp_only_scope_requires_checkpointing() -> None:
    """MLP-only selection must not silently become an uncheckpointed full layer."""
    with pytest.raises(ValueError, match="requires use_checkpoint=True"):
        SparseTransformerBlock(
            channels=4,
            num_heads=1,
            use_checkpoint=False,
            gradient_checkpoint_scope=SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY,
        )
    with pytest.raises(ValueError, match="requires use_checkpoint=True"):
        Encoder(
            in_channels=1,
            model_channels=4,
            num_blocks=1,
            num_heads=1,
            use_checkpoint=False,
            gradient_checkpoint_scope=SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY,
        )


def test_vision_checkpoint_scope_defaults_propagation_and_state_schema() -> None:
    """The default stays historical and full model/optimizer state loads across scopes."""
    config = AutoencoderKLConfig()
    assert config.encoder_gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
    assert config.encoder_mlp_only_checkpoint_max_tokens is None
    assert config.decoder_no_checkpoint_max_tokens is None

    common_kwargs: dict[str, object] = {
        "patch_size": (1, 1, 1),
        "in_channels": 1,
        "out_channels": 1,
        "latent_channels": 1,
        "encoder_model_channels": 4,
        "encoder_num_blocks": 2,
        "encoder_num_heads": 1,
        "encoder_mlp_channels": 8,
        "encoder_pe_mode": "ape",
        "encoder_qk_rms_norm": False,
        "decoder_model_channels": 4,
        "decoder_num_blocks": 1,
        "decoder_num_heads": 1,
        "decoder_mlp_channels": 8,
        "decoder_pe_mode": "ape",
        "decoder_qk_rms_norm": False,
        "pretrained_model_name": None,
        "use_checkpoint": True,
        "encoder_checkpoint_group_size": 4,
    }
    control = AutoencoderKL(**cast(Any, common_kwargs))
    candidate = AutoencoderKL(
        **cast(Any, common_kwargs),
        encoder_gradient_checkpoint_scope=SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY,
    )
    dynamic_candidate = AutoencoderKL(
        **cast(Any, common_kwargs),
        encoder_mlp_only_checkpoint_max_tokens=24_576,
    )
    dynamic_decoder_candidate = AutoencoderKL(
        **cast(Any, common_kwargs),
        decoder_no_checkpoint_max_tokens=8_448,
    )

    assert control.encoder_gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
    assert candidate.encoder_gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY
    assert candidate.encoder.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY
    assert candidate.encoder.checkpoint_group_size == 4
    assert dynamic_candidate.encoder_mlp_only_checkpoint_max_tokens == 24_576
    assert dynamic_decoder_candidate.decoder_no_checkpoint_max_tokens == 8_448
    assert all(
        block.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY
        for block in candidate.encoder.blocks
    )
    assert all(
        block.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
        for block in candidate.decoder.blocks
    )
    assert control.state_dict().keys() == candidate.state_dict().keys()
    assert control.state_dict().keys() == dynamic_candidate.state_dict().keys()
    assert control.state_dict().keys() == dynamic_decoder_candidate.state_dict().keys()
    assert not any("checkpoint_scope" in key for key in candidate.state_dict())
    assert not any("checkpoint_scope" in key for key in dynamic_candidate.state_dict())
    assert not any("decoder_no_checkpoint" in key for key in dynamic_decoder_candidate.state_dict())
    assert not candidate.encoder._can_use_grouped_checkpointing(
        hidden_states=None,
        kv_cache_size=None,
        temporal_causal_mask=False,
    )
    assert control.encoder._can_use_grouped_checkpointing(
        hidden_states=None,
        kv_cache_size=None,
        temporal_causal_mask=False,
    )

    control_optimizer = torch.optim.AdamW(control.parameters(), lr=1.0e-4, foreach=False)
    for parameter in control.parameters():
        parameter.grad = torch.full_like(parameter, 0.125)  # [*P]
    control_optimizer.step()

    incompatible = candidate.load_state_dict(deepcopy(control.state_dict()), strict=True)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    candidate_optimizer = torch.optim.AdamW(candidate.parameters(), lr=1.0e-4, foreach=False)
    candidate_optimizer.load_state_dict(deepcopy(control_optimizer.state_dict()))

    control_named_parameters = dict(control.named_parameters())
    candidate_named_parameters = dict(candidate.named_parameters())
    assert control_named_parameters.keys() == candidate_named_parameters.keys()
    for name, control_parameter in control_named_parameters.items():
        candidate_parameter = candidate_named_parameters[name]
        torch.testing.assert_close(candidate_parameter, control_parameter, rtol=0.0, atol=0.0)
        control_state = control_optimizer.state[control_parameter]
        candidate_state = candidate_optimizer.state[candidate_parameter]
        assert control_state.keys() == candidate_state.keys()
        for state_name, control_value in control_state.items():
            candidate_value = candidate_state[state_name]
            if isinstance(control_value, torch.Tensor):
                torch.testing.assert_close(candidate_value, control_value, rtol=0.0, atol=0.0)
            else:
                assert candidate_value == control_value


@pytest.mark.parametrize("invalid_threshold", [0, -1, True, False, 1.5, "4", [], {}])
def test_call_local_encoder_checkpoint_rejects_invalid_thresholds(invalid_threshold: object) -> None:
    """The optional token bound must be a positive non-boolean integer."""
    with pytest.raises(ValueError, match="encoder_mlp_only_checkpoint_max_tokens must be a positive integer"):
        _build_autoencoder(encoder_mlp_only_checkpoint_max_tokens=cast(Any, invalid_threshold))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"use_checkpoint": False},
            "requires encoder checkpointing",
        ),
        (
            {"encoder_use_checkpoint": False},
            "requires encoder checkpointing",
        ),
        (
            {"encoder_gradient_checkpoint_scope": SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY},
            "requires encoder_gradient_checkpoint_scope='full_layer'",
        ),
        (
            {"freeze_encoder": True},
            "incompatible with freeze_encoder=True",
        ),
    ],
)
def test_call_local_encoder_checkpoint_rejects_incompatible_configurations(
    overrides: dict[str, object],
    message: str,
) -> None:
    """The dynamic optimization must not silently degrade to a no-op or nested mode."""
    with pytest.raises(ValueError, match=message):
        _build_autoencoder(
            encoder_mlp_only_checkpoint_max_tokens=4,
            **cast(Any, overrides),
        )


@pytest.mark.parametrize(
    ("max_tokens", "token_count", "expected_scope"),
    [
        (None, 4, SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER),
        (4, 4, SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY),
        (4, 5, SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER),
    ],
)
def test_call_local_encoder_checkpoint_selects_by_physical_token_count_and_restores(
    monkeypatch: pytest.MonkeyPatch,
    max_tokens: int | None,
    token_count: int,
    expected_scope: str,
) -> None:
    """The inclusive token gate applies only during one physical encoder call."""
    model = _build_autoencoder(encoder_mlp_only_checkpoint_max_tokens=max_tokens)
    model.train()
    observed_scopes: list[tuple[str, tuple[str, ...]]] = []

    def _recording_forward(
        x: SparseTensor,  # [B,*S,C]
        kv_cache: dict[str, SparseTensor] | None = None,
    ) -> tuple[SparseTensor, dict[str, SparseTensor]]:
        del kv_cache
        observed_scopes.append(
            (
                model.encoder.gradient_checkpoint_scope,
                tuple(block.gradient_checkpoint_scope for block in model.encoder.blocks),
            )
        )
        return x, {}

    monkeypatch.setattr(model.encoder, "forward", _recording_forward)
    sparse = _make_sparse_sample(torch.randn(token_count, 1, requires_grad=True))  # [B,*S,C]
    output, kv_cache = model._run_main_encoder(sparse)  # [B,*S,C], cache

    assert output is sparse
    assert kv_cache == {}
    assert observed_scopes == [(expected_scope, (expected_scope, expected_scope))]
    assert model.encoder.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
    assert all(
        block.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
        for block in model.encoder.blocks
    )


def test_call_local_encoder_checkpoint_is_training_and_autograd_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Evaluation and no-grad calls retain the configured full-layer scope."""
    model = _build_autoencoder(encoder_mlp_only_checkpoint_max_tokens=4)
    observed_scopes: list[str] = []

    def _recording_forward(
        x: SparseTensor,  # [B,*S,C]
        kv_cache: dict[str, SparseTensor] | None = None,
    ) -> tuple[SparseTensor, dict[str, SparseTensor]]:
        del kv_cache
        observed_scopes.append(model.encoder.gradient_checkpoint_scope)
        return x, {}

    monkeypatch.setattr(model.encoder, "forward", _recording_forward)
    sparse = _make_sparse_sample(torch.randn(4, 1, requires_grad=True))  # [B,*S,C]

    model.eval()
    model._run_main_encoder(sparse)
    model.train()
    with torch.no_grad():
        model._run_main_encoder(sparse)

    assert observed_scopes == [
        SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER,
        SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER,
    ]


def test_call_local_encoder_checkpoint_restores_after_encoder_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed physical encoder call must leave no temporary module mutation."""
    model = _build_autoencoder(encoder_mlp_only_checkpoint_max_tokens=4)
    model.train()

    def _raise_from_encoder(
        x: SparseTensor,  # [B,*S,C]
        kv_cache: dict[str, SparseTensor] | None = None,
    ) -> tuple[SparseTensor, dict[str, SparseTensor]]:
        del x, kv_cache
        assert model.encoder.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY
        assert all(
            block.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY
            for block in model.encoder.blocks
        )
        raise RuntimeError("injected encoder failure")

    monkeypatch.setattr(model.encoder, "forward", _raise_from_encoder)
    sparse = _make_sparse_sample(torch.randn(4, 1, requires_grad=True))  # [B,*S,C]

    with pytest.raises(RuntimeError, match="injected encoder failure"):
        model._run_main_encoder(sparse)

    assert model.encoder.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
    assert all(
        block.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
        for block in model.encoder.blocks
    )


def test_call_local_encoder_checkpoint_fails_closed_on_divergent_module_scope() -> None:
    """Runtime module mutations must not be overwritten by the temporary scope."""
    model = _build_autoencoder(encoder_mlp_only_checkpoint_max_tokens=4)
    model.train()
    model.encoder.blocks[0].gradient_checkpoint_scope = SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY
    sparse = _make_sparse_sample(torch.randn(4, 1, requires_grad=True))  # [B,*S,C]

    with pytest.raises(RuntimeError, match="encoder and every block.*full_layer"):
        model._run_main_encoder(sparse)

    assert model.encoder.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
    assert model.encoder.blocks[0].gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY
    assert model.encoder.blocks[1].gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER


@pytest.mark.parametrize("mutation", ["encoder_checkpoint", "block_checkpoint", "block_training"])
def test_call_local_encoder_checkpoint_fails_closed_on_inactive_runtime_checkpoint(
    mutation: str,
) -> None:
    """A qualifying call must not silently run without every intended MLP checkpoint."""
    model = _build_autoencoder(encoder_mlp_only_checkpoint_max_tokens=4)
    model.train()
    if mutation == "encoder_checkpoint":
        model.encoder.use_checkpoint = False
    elif mutation == "block_checkpoint":
        model.encoder.blocks[0].use_checkpoint = False
    elif mutation == "block_training":
        model.encoder.blocks[0].eval()
    else:
        raise ValueError(f"Unsupported runtime mutation: {mutation!r}.")
    sparse = _make_sparse_sample(torch.randn(4, 1, requires_grad=True))  # [B,*S,C]

    with pytest.raises(RuntimeError, match="training mode with checkpointing enabled"):
        model._run_main_encoder(sparse)

    assert model.encoder.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
    assert all(
        block.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
        for block in model.encoder.blocks
    )


def test_call_local_encoder_checkpoint_preserves_mlp_only_outputs_and_gradients_after_restoration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restoring full-layer module state before backward must not change the saved MLP replay."""
    torch.manual_seed(47)
    dynamic = _build_autoencoder(encoder_mlp_only_checkpoint_max_tokens=8)
    reference = _build_autoencoder(
        encoder_gradient_checkpoint_scope=SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY,
    )
    reference.load_state_dict(deepcopy(dynamic.state_dict()), strict=True)
    dynamic.train()
    reference.train()
    counts = {"attention": 0, "mlp": 0}
    _install_attention_counter(monkeypatch, path="sparse", counts=counts)
    base_feats = torch.randn(5, 1)  # [T,C]

    dynamic_feats = base_feats.detach().clone().requires_grad_(True)  # [T,C]
    dynamic_output, _ = dynamic._run_main_encoder(_make_sparse_sample(dynamic_feats))  # [B,*S,D], cache
    assert dynamic.encoder.gradient_checkpoint_scope == SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER
    dynamic_loss = dynamic_output.feats.float().square().sum()  # []
    dynamic_loss.backward()
    assert counts["attention"] == len(dynamic.encoder.blocks)
    assert dynamic_feats.grad is not None

    counts["attention"] = 0
    reference_feats = base_feats.detach().clone().requires_grad_(True)  # [T,C]
    reference_output, _ = reference._run_main_encoder(_make_sparse_sample(reference_feats))  # [B,*S,D], cache
    reference_loss = reference_output.feats.float().square().sum()  # []
    reference_loss.backward()
    assert counts["attention"] == len(reference.encoder.blocks)
    assert reference_feats.grad is not None

    torch.testing.assert_close(dynamic_output.feats, reference_output.feats, rtol=0.0, atol=0.0)
    torch.testing.assert_close(dynamic_loss, reference_loss, rtol=0.0, atol=0.0)
    torch.testing.assert_close(dynamic_feats.grad, reference_feats.grad, rtol=0.0, atol=0.0)
    dynamic_parameters = dict(dynamic.named_parameters())
    reference_parameters = dict(reference.named_parameters())
    assert dynamic_parameters.keys() == reference_parameters.keys()
    for name, dynamic_parameter in dynamic_parameters.items():
        reference_parameter = reference_parameters[name]
        assert (dynamic_parameter.grad is None) == (reference_parameter.grad is None), name
        if dynamic_parameter.grad is not None:
            assert reference_parameter.grad is not None
            torch.testing.assert_close(dynamic_parameter.grad, reference_parameter.grad, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("invalid_threshold", [0, -1, True, False, 1.5, "8448", [], {}])
def test_call_local_decoder_no_checkpoint_rejects_invalid_thresholds(invalid_threshold: object) -> None:
    """The optional decoder token bound must be a positive non-boolean integer."""
    with pytest.raises(ValueError, match="decoder_no_checkpoint_max_tokens must be a positive integer"):
        _build_autoencoder(decoder_no_checkpoint_max_tokens=cast(Any, invalid_threshold))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"use_checkpoint": False}, "requires decoder checkpointing"),
        ({"decoder_use_checkpoint": False}, "requires decoder checkpointing"),
        ({"use_decoder": False}, "requires use_decoder=True"),
        ({"decoder_temporal_mode": "causal_mask"}, "requires decoder_temporal_mode='bidirectional'"),
        ({"decoder_multiscale": {0: {"model_channels": 4}}}, "does not support multiscale decoders"),
    ],
)
def test_call_local_decoder_no_checkpoint_rejects_incompatible_configurations(
    overrides: dict[str, object],
    message: str,
) -> None:
    """The optimization must reject configurations without its safe execution path."""
    with pytest.raises(ValueError, match=message):
        _build_autoencoder(
            decoder_no_checkpoint_max_tokens=8_448,
            **cast(Any, overrides),
        )


@pytest.mark.parametrize(
    ("max_tokens", "token_count", "expected_checkpoint"),
    [
        (None, 4, True),
        (4, 4, False),
        (4, 5, True),
    ],
)
def test_call_local_decoder_no_checkpoint_selects_by_physical_token_count_and_restores(
    monkeypatch: pytest.MonkeyPatch,
    max_tokens: int | None,
    token_count: int,
    expected_checkpoint: bool,
) -> None:
    """The inclusive decoder token gate applies only during one physical call."""
    model = _build_autoencoder(decoder_no_checkpoint_max_tokens=max_tokens)
    model.train()
    observed_checkpoints: list[tuple[bool, tuple[bool, ...]]] = []

    def _recording_forward(
        z: SparseTensor,  # [B,*S,L]
        kv_cache: dict[str, SparseTensor] | None = None,
        kv_cache_size: int | None = None,
        kv_cache_detach: bool = True,
        temporal_causal_mask: bool = False,
    ) -> tuple[SparseTensor, dict[str, SparseTensor]]:
        del kv_cache, kv_cache_size, kv_cache_detach, temporal_causal_mask
        observed_checkpoints.append(
            (
                model.decoder.use_checkpoint,
                tuple(block.use_checkpoint for block in model.decoder.blocks),
            )
        )
        return z, {}

    monkeypatch.setattr(model.decoder, "forward", _recording_forward)
    latent = _make_sparse_sample(torch.randn(token_count, 1, requires_grad=True))  # [B,*S,L]
    output, kv_cache = model._run_main_decoder(
        latent,
        model.decoder,
        kv_cache=None,
        kv_cache_size=None,
        kv_cache_detach=True,
        temporal_causal_mask=False,
    )  # [B,*S,Cout], cache

    assert output is latent
    assert kv_cache == {}
    assert observed_checkpoints == [(expected_checkpoint, (expected_checkpoint,) * len(model.decoder.blocks))]
    assert model.decoder.use_checkpoint
    assert all(block.use_checkpoint for block in model.decoder.blocks)


@pytest.mark.parametrize("runtime_mode", ["eval", "no_grad", "kv_cache", "causal_mask"])
def test_call_local_decoder_no_checkpoint_keeps_checkpoint_outside_supported_training_call(
    monkeypatch: pytest.MonkeyPatch,
    runtime_mode: str,
) -> None:
    """Non-training, cached, and causal calls retain checkpointing."""
    model = _build_autoencoder(decoder_no_checkpoint_max_tokens=4)
    model.train()
    observed_checkpoints: list[bool] = []

    def _recording_forward(
        z: SparseTensor,  # [B,*S,L]
        kv_cache: dict[str, SparseTensor] | None = None,
        kv_cache_size: int | None = None,
        kv_cache_detach: bool = True,
        temporal_causal_mask: bool = False,
    ) -> tuple[SparseTensor, dict[str, SparseTensor]]:
        del kv_cache, kv_cache_size, kv_cache_detach, temporal_causal_mask
        observed_checkpoints.append(model.decoder.use_checkpoint)
        return z, {}

    monkeypatch.setattr(model.decoder, "forward", _recording_forward)
    latent = _make_sparse_sample(torch.randn(4, 1, requires_grad=True))  # [B,*S,L]
    if runtime_mode == "eval":
        model.eval()
    if runtime_mode == "no_grad":
        with torch.no_grad():
            model._run_main_decoder(
                latent,
                model.decoder,
                kv_cache=None,
                kv_cache_size=None,
                kv_cache_detach=True,
                temporal_causal_mask=False,
            )
    else:
        model._run_main_decoder(
            latent,
            model.decoder,
            kv_cache=None,
            kv_cache_size=1 if runtime_mode == "kv_cache" else None,
            kv_cache_detach=True,
            temporal_causal_mask=runtime_mode == "causal_mask",
        )

    assert observed_checkpoints == [True]


def test_call_local_decoder_no_checkpoint_restores_after_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed uncheckpointed call must restore every decoder checkpoint flag."""
    model = _build_autoencoder(decoder_no_checkpoint_max_tokens=4)
    model.train()

    def _raise_from_decoder(*args: object, **kwargs: object) -> tuple[SparseTensor, dict[str, SparseTensor]]:
        del args, kwargs
        assert not model.decoder.use_checkpoint
        assert all(not block.use_checkpoint for block in model.decoder.blocks)
        raise RuntimeError("injected decoder failure")

    monkeypatch.setattr(model.decoder, "forward", _raise_from_decoder)
    latent = _make_sparse_sample(torch.randn(4, 1, requires_grad=True))  # [B,*S,L]

    with pytest.raises(RuntimeError, match="injected decoder failure"):
        model._run_main_decoder(
            latent,
            model.decoder,
            kv_cache=None,
            kv_cache_size=None,
            kv_cache_detach=True,
            temporal_causal_mask=False,
        )
    assert model.decoder.use_checkpoint
    assert all(block.use_checkpoint for block in model.decoder.blocks)


@pytest.mark.parametrize("mutation", ["decoder_checkpoint", "block_checkpoint", "block_training"])
def test_call_local_decoder_no_checkpoint_fails_closed_on_inactive_runtime_checkpoint(mutation: str) -> None:
    """A qualifying call must not hide pre-existing inactive checkpoint state."""
    model = _build_autoencoder(decoder_no_checkpoint_max_tokens=4)
    model.train()
    if mutation == "decoder_checkpoint":
        model.decoder.use_checkpoint = False
    elif mutation == "block_checkpoint":
        model.decoder.blocks[0].use_checkpoint = False
    elif mutation == "block_training":
        model.decoder.blocks[0].eval()
    else:
        raise ValueError(f"Unsupported runtime mutation: {mutation!r}.")
    latent = _make_sparse_sample(torch.randn(4, 1, requires_grad=True))  # [B,*S,L]

    with pytest.raises(RuntimeError, match="training mode with checkpointing enabled"):
        model._run_main_decoder(
            latent,
            model.decoder,
            kv_cache=None,
            kv_cache_size=None,
            kv_cache_detach=True,
            temporal_causal_mask=False,
        )


def test_mlp_only_scope_rejects_unsupported_sparse_modes() -> None:
    """Cached, temporal, multiscale, and flat-KV paths must fail closed."""
    block = _build_block(SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY)
    feats = torch.randn(5, 4, requires_grad=True)  # [T,C]
    sparse = _make_sparse_sample(feats)  # [B,*S,C]
    cu_seqlens = torch.tensor([0, 5], dtype=torch.int32)  # [B+1]
    current_times = torch.zeros(5, dtype=torch.int32)  # [T]

    with pytest.raises(NotImplementedError, match="KV-cache"):
        block(sparse, kv_cache={})
    with pytest.raises(NotImplementedError, match="KV-cache"):
        block(sparse, kv_cache_size=4)
    with pytest.raises(NotImplementedError, match="temporal masking"):
        block.forward_no_cache(sparse, temporal_causal_mask=True)

    block.multiscale = {"factor": [1, 1, 1], "channel_duplication": 1}
    with pytest.raises(NotImplementedError, match="multiscale"):
        block.forward_no_cache(sparse)
    with pytest.raises(NotImplementedError, match="multiscale"):
        block.forward_tensor_no_cache(
            feats,
            q_seqlen=[5],
            cu_seqlens_q=cu_seqlens,
            max_q_seqlen=5,
        )
    block.multiscale = None

    with pytest.raises(NotImplementedError, match="KV-cache"):
        block.forward_tensor_flat_kv(
            feats,
            current_times=current_times,
            q_seqlen=[5],
            cu_seqlens_q=cu_seqlens,
            max_q_seqlen=5,
        )


def test_sparse_transformer_grouping_is_effective_only_for_full_layer_scope() -> None:
    """The stack-level grouping predicate must reject MLP-only block scopes."""
    full_layer = Encoder(
        in_channels=1,
        model_channels=4,
        num_blocks=4,
        num_heads=1,
        use_checkpoint=True,
        checkpoint_group_size=4,
    )
    mlp_only = Encoder(
        in_channels=1,
        model_channels=4,
        num_blocks=4,
        num_heads=1,
        use_checkpoint=True,
        checkpoint_group_size=4,
        gradient_checkpoint_scope=SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY,
    )
    for stack in (full_layer, mlp_only):
        stack.train()

    assert full_layer._can_use_grouped_checkpointing(
        hidden_states=None,
        kv_cache_size=None,
        temporal_causal_mask=False,
    )
    assert not mlp_only._can_use_grouped_checkpointing(
        hidden_states=None,
        kv_cache_size=None,
        temporal_causal_mask=False,
    )

    full_layer.blocks[0].gradient_checkpoint_scope = SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY
    assert not full_layer._can_use_grouped_checkpointing(
        hidden_states=None,
        kv_cache_size=None,
        temporal_causal_mask=False,
    )


def test_encoder_mlp_only_scope_uses_sparse_fallback_for_nonuniform_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nonuniform training batches must retain the real sparse checkpoint path."""
    encoder = Encoder(
        in_channels=4,
        model_channels=4,
        num_blocks=1,
        num_heads=2,
        mlp_channels=8,
        pe_mode="ape",
        qk_rms_norm=False,
        use_checkpoint=True,
        dense_train_backend="auto",
        checkpoint_group_size=4,
        gradient_checkpoint_scope=SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY,
    )
    encoder.train()
    counts = {"attention": 0, "mlp": 0}
    _install_attention_counter(monkeypatch, path="sparse", counts=counts)
    _instrument_stochastic_mlp(encoder.blocks[0], counts)
    first_feats = torch.randn(5, 4, requires_grad=True)  # [T1,C]
    second_feats = torch.randn(3, 4, requires_grad=True)  # [T2,C]
    sparse = sparse_cat(  # [B,*S,C]
        [_make_sparse_sample(first_feats), _make_sparse_sample(second_feats)],
        dim=0,
    )
    assert sparse.get_batch_seq_lens() == [5, 3]
    assert sparse_autoencoder._sparse_tensor_to_dense_batch_tokens(sparse) is None

    output, kv_cache = encoder(sparse)  # [B,*S,C]
    output.feats.float().square().sum().backward()

    assert kv_cache == {}
    assert output.get_batch_seq_lens() == [5, 3]
    assert counts == {"attention": 1, "mlp": 2}
    assert first_feats.grad is not None
    assert second_feats.grad is not None
