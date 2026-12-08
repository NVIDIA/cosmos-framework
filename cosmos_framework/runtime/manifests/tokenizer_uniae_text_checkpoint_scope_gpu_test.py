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

"""CUDA exactness regression for the Nemotron text checkpoint scopes."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import partial

import pytest
import torch

from cosmos_framework.model.attention.natten import NATTEN_SUPPORTED
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder_mrope import (
    build_multimodal_rope_position_ids,
)
from cosmos_framework.runtime.manifests.tokenizer_uniae_text import (
    NEMOTRON_2B_SPEC,
    TEXT_DECODER_CHECKPOINT_SCOPE_FULL_LAYER,
    TEXT_DECODER_POSITION_EMBEDDING_MROPE,
    TextDecoderWrapper,
    _forward_nemotron_mlp_sublayer,
    _forward_nemotron_natten_attention_sublayer,
    _forward_nemotron_natten_decoder_layer,
)

pytestmark = [
    pytest.mark.L1,
    pytest.mark.GPU,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for text checkpoint validation"),
    pytest.mark.skipif(not NATTEN_SUPPORTED, reason="NATTEN is required for text checkpoint validation"),
]


class _IdentityRotaryEmbedding(torch.nn.Module):
    """Return identity RoPE coefficients with the production tensor layout."""

    def forward(
        self,
        value_states: torch.Tensor,  # [B,Hkv,T,Dh]
        position_ids: torch.Tensor,  # [B,T]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cosine = torch.ones(
            value_states.shape[0],
            1,
            position_ids.shape[1],
            value_states.shape[-1],
            dtype=value_states.dtype,
            device=value_states.device,
        )  # [B,1,T,Dh]
        return cosine, torch.zeros_like(cosine)  # each [B,1,T,Dh]


class _TestAttention(torch.nn.Module):
    """Minimal grouped-query attention module matching the Nemotron contract."""

    hidden_size: int = 256
    num_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 64

    def __init__(self) -> None:
        super().__init__()
        key_value_size = self.num_key_value_heads * self.head_dim
        self.q_proj = torch.nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.k_proj = torch.nn.Linear(self.hidden_size, key_value_size, bias=False)
        self.v_proj = torch.nn.Linear(self.hidden_size, key_value_size, bias=False)
        self.o_proj = torch.nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.rotary_emb = _IdentityRotaryEmbedding()


class _TestLayer(torch.nn.Module):
    """Minimal BF16 Nemotron-like layer for checkpoint equivalence."""

    def __init__(self) -> None:
        super().__init__()
        hidden_size = _TestAttention.hidden_size
        self.input_layernorm = torch.nn.RMSNorm(hidden_size)
        self.self_attn = _TestAttention()
        self.post_attention_layernorm = torch.nn.RMSNorm(hidden_size)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, 512, bias=False),
            torch.nn.GELU(),
            torch.nn.Dropout(p=0.1),
            torch.nn.Linear(512, hidden_size, bias=False),
        )


class _MropeRotaryEmbedding(torch.nn.Module):
    """Supply production-width inverse frequencies to the mRoPE builder."""

    inv_freq: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        head_dim = 128
        inv_freq = 1.0 / (100_000_000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))  # [Dh/2]
        self.register_buffer("inv_freq", inv_freq, persistent=False)


class _MropeTestAttention(torch.nn.Module):
    """Minimal production-head-width attention module for real NATTEN mRoPE."""

    hidden_size: int = 256
    num_heads: int = 2
    num_key_value_heads: int = 1
    head_dim: int = 128

    def __init__(self) -> None:
        super().__init__()
        key_value_size = self.num_key_value_heads * self.head_dim
        self.q_proj = torch.nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.k_proj = torch.nn.Linear(self.hidden_size, key_value_size, bias=False)
        self.v_proj = torch.nn.Linear(self.hidden_size, key_value_size, bias=False)
        self.o_proj = torch.nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.rotary_emb = _MropeRotaryEmbedding()


class _MropeTestLayer(torch.nn.Module):
    """Minimal Nemotron-shaped layer used by the end-to-end mRoPE CUDA gate."""

    def __init__(self) -> None:
        super().__init__()
        hidden_size = _MropeTestAttention.hidden_size
        self.input_layernorm = torch.nn.RMSNorm(hidden_size)
        self.self_attn = _MropeTestAttention()
        self.post_attention_layernorm = torch.nn.RMSNorm(hidden_size)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, 512, bias=False),
            torch.nn.GELU(),
            torch.nn.Linear(512, hidden_size, bias=False),
        )


@dataclass(frozen=True)
class _LayerRun:
    """State captured from one production-optimizer checkpoint-scope step."""

    output: torch.Tensor
    loss: torch.Tensor
    input_gradient: torch.Tensor
    parameter_gradients: dict[str, torch.Tensor]
    cpu_rng_state: torch.Tensor
    cuda_rng_state: torch.Tensor
    updated_parameters: dict[str, torch.Tensor]
    optimizer_state: dict[str, dict[str, torch.Tensor]]
    optimizer_step: int


def _run_layer(
    layer: _TestLayer,
    hidden_states: torch.Tensor,  # [1,T,D]
    position_ids: torch.Tensor,  # [1,T]
    cumulative_seqlen: torch.Tensor,  # [B+1]
    *,
    mlp_only: bool,
) -> _LayerRun:
    """Run one checkpoint scope through backward and a production FusedAdam update."""
    from cosmos_framework.trainer.optimization.tokenizer.fused_adam import FusedAdam

    optimizer = FusedAdam(layer.parameters(), lr=1.0e-4, weight_decay=0.01)
    sequence_length = hidden_states.shape[1]
    if mlp_only:
        output = _forward_nemotron_natten_attention_sublayer(
            layer,
            hidden_states,
            position_ids,
            cumulative_seqlen,
            sequence_length,
        )  # [1,T,D]
        output = torch.utils.checkpoint.checkpoint(
            partial(_forward_nemotron_mlp_sublayer, layer),
            output,
            preserve_rng_state=True,
            use_reentrant=False,
        )  # [1,T,D]
    else:
        output = torch.utils.checkpoint.checkpoint(
            partial(
                _forward_nemotron_natten_decoder_layer,
                layer,
                position_ids=position_ids,
                cumulative_seqlen=cumulative_seqlen,
                max_seqlen=sequence_length,
            ),
            hidden_states,
            preserve_rng_state=True,
            use_reentrant=False,
        )  # [1,T,D]
    loss = output.float().square().mean()  # []
    loss.backward()
    assert hidden_states.grad is not None
    parameter_gradients: dict[str, torch.Tensor] = {}
    for name, parameter in layer.named_parameters():
        assert parameter.grad is not None, name
        parameter_gradients[name] = parameter.grad.detach().clone()
    cpu_rng_state = torch.get_rng_state().clone()
    cuda_rng_state = torch.cuda.get_rng_state(device=hidden_states.device).clone()
    optimizer.step()
    updated_parameters = {name: parameter.detach().clone() for name, parameter in layer.named_parameters()}
    optimizer_state: dict[str, dict[str, torch.Tensor]] = {}
    for name, parameter in layer.named_parameters():
        state = optimizer.state[parameter]
        optimizer_state[name] = {
            state_name: state_tensor.detach().clone()
            for state_name, state_tensor in state.items()
            if isinstance(state_tensor, torch.Tensor)
        }
    optimizer_step = optimizer.param_groups[0]["step"]
    if isinstance(optimizer_step, torch.Tensor):
        optimizer_step = int(optimizer_step.item())
    return _LayerRun(
        output=output.detach(),
        loss=loss.detach(),
        input_gradient=hidden_states.grad.detach().clone(),
        parameter_gradients=parameter_gradients,
        cpu_rng_state=cpu_rng_state,
        cuda_rng_state=cuda_rng_state,
        updated_parameters=updated_parameters,
        optimizer_state=optimizer_state,
        optimizer_step=int(optimizer_step),
    )


def test_mlp_only_checkpoint_preserves_exact_output_rng_and_gradients() -> None:
    """The narrower scope must match full-layer checkpointing on a real BF16 NATTEN layer."""
    torch.manual_seed(47)
    torch.cuda.manual_seed_all(47)
    control_layer = _TestLayer().to(device="cuda", dtype=torch.bfloat16)
    candidate_layer = deepcopy(control_layer)
    base_hidden_states = torch.randn(1, 256, 256, device="cuda", dtype=torch.bfloat16)  # [1,T,D]
    position_ids = torch.arange(256, device="cuda", dtype=torch.long).unsqueeze(0)  # [1,T]
    cumulative_seqlen = torch.tensor([0, 256], device="cuda", dtype=torch.int32)  # [B+1]

    torch.manual_seed(83)
    torch.cuda.manual_seed_all(83)
    control = _run_layer(
        control_layer,
        base_hidden_states.detach().clone().requires_grad_(True),  # [1,T,D]
        position_ids,
        cumulative_seqlen,
        mlp_only=False,
    )
    torch.manual_seed(83)
    torch.cuda.manual_seed_all(83)
    candidate = _run_layer(
        candidate_layer,
        base_hidden_states.detach().clone().requires_grad_(True),  # [1,T,D]
        position_ids,
        cumulative_seqlen,
        mlp_only=True,
    )

    assert torch.equal(candidate.output, control.output)
    assert torch.equal(candidate.loss, control.loss)
    assert torch.equal(candidate.input_gradient, control.input_gradient)
    assert torch.equal(candidate.cpu_rng_state, control.cpu_rng_state)
    assert torch.equal(candidate.cuda_rng_state, control.cuda_rng_state)
    assert candidate.parameter_gradients.keys() == control.parameter_gradients.keys()
    assert candidate.updated_parameters.keys() == control.updated_parameters.keys()
    assert candidate.optimizer_state.keys() == control.optimizer_state.keys()
    assert candidate.optimizer_step == control.optimizer_step == 1
    for name in control.parameter_gradients:
        assert torch.equal(candidate.parameter_gradients[name], control.parameter_gradients[name]), name
        assert torch.equal(candidate.updated_parameters[name], control.updated_parameters[name]), name
        assert candidate.optimizer_state[name].keys() == control.optimizer_state[name].keys()
        for state_name in control.optimizer_state[name]:
            assert torch.equal(
                candidate.optimizer_state[name][state_name],
                control.optimizer_state[name][state_name],
            ), f"{name}.{state_name}"


def test_mrope_packed_training_runs_real_natten_forward_and_backward() -> None:
    """The complete CUDA position-builder path must execute through real NATTEN."""
    torch.manual_seed(7304)
    torch.cuda.manual_seed_all(7304)
    wrapper = TextDecoderWrapper.__new__(TextDecoderWrapper)
    torch.nn.Module.__init__(wrapper)
    wrapper.spec = NEMOTRON_2B_SPEC
    wrapper.position_embedding_mode = TEXT_DECODER_POSITION_EMBEDDING_MROPE
    wrapper.packed_attention_backend = "natten"
    wrapper._manual_gradient_checkpointing_enabled = False
    wrapper.gradient_checkpoint_scope = TEXT_DECODER_CHECKPOINT_SCOPE_FULL_LAYER
    wrapper.text_decoder = torch.nn.Module()
    wrapper.text_decoder.model = torch.nn.Module()
    wrapper.text_decoder.model.layers = torch.nn.ModuleList([_MropeTestLayer().to(device="cuda", dtype=torch.bfloat16)])
    wrapper.text_decoder.model.norm = torch.nn.RMSNorm(_MropeTestAttention.hidden_size).to(
        device="cuda",
        dtype=torch.bfloat16,
    )
    wrapper.train()

    input_ids = torch.tensor(
        [[10, 20, 22, 22, 22, 22, 21, 30, 22, 22, 22, 22, 21, 11]],
        device="cuda",
        dtype=torch.long,
    )  # [B,T]
    segment_ids = torch.zeros_like(input_ids)  # [B,T]
    image_patch_indices = torch.tensor([2, 3, 4, 5, 8, 9, 10, 11], device="cuda", dtype=torch.long)  # [N]
    image_coords = torch.tensor(
        [
            [7, 4, 8, 0],
            [7, 4, 9, 0],
            [7, 5, 8, 0],
            [7, 5, 9, 0],
            [9, 12, 20, 0],
            [9, 12, 21, 0],
            [9, 13, 20, 0],
            [9, 13, 21, 0],
        ],
        device="cuda",
        dtype=torch.int32,
    )  # [N,4]
    position_ids = build_multimodal_rope_position_ids(
        input_ids=input_ids,
        image_patch_indices=image_patch_indices,
        image_coords=image_coords,
        segment_ids=segment_ids,
        pad_token_id=0,
        vision_token_id=22,
    )  # [3,B,T]
    cumulative_seqlen = torch.tensor([0, input_ids.shape[1]], device="cuda", dtype=torch.int32)  # [R+1]
    text_embeds = torch.randn(
        1,
        input_ids.shape[1],
        _MropeTestAttention.hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )  # [B,T,D]

    output = wrapper._forward_from_embeddings(
        text_embeds=text_embeds,
        position_ids=position_ids,
        packed_cumulative_seqlen=cumulative_seqlen,
        packed_max_seqlen=input_ids.shape[1],
    ).last_hidden_state  # [B,T,D]
    loss = output.float().square().mean()  # []
    loss.backward()

    assert output.shape == text_embeds.shape
    assert torch.isfinite(output).all()  # []
    assert torch.isfinite(loss)  # []
    assert text_embeds.grad is not None
    assert torch.isfinite(text_embeds.grad).all()  # []
    for parameter in wrapper.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()  # []
    attention_module = wrapper.text_decoder.model.layers[0].self_attn
    for projection_name in ("q_proj", "k_proj", "v_proj"):
        projection = getattr(attention_module, projection_name)
        assert projection.weight.grad is not None
        nonzero_gradient_count = torch.count_nonzero(projection.weight.grad)  # []
        assert int(nonzero_gradient_count.item()) > 0


def test_mrope_nonpacked_cuda_cache_matches_full_forward() -> None:
    """The production-width CUDA mRoPE cache must match full causal recomputation."""
    torch.manual_seed(7305)
    torch.cuda.manual_seed_all(7305)
    wrapper = TextDecoderWrapper.__new__(TextDecoderWrapper)
    torch.nn.Module.__init__(wrapper)
    wrapper.spec = NEMOTRON_2B_SPEC
    wrapper.position_embedding_mode = TEXT_DECODER_POSITION_EMBEDDING_MROPE
    wrapper.packed_attention_backend = "natten"
    wrapper.text_decoder = torch.nn.Module()
    wrapper.text_decoder.model = torch.nn.Module()
    wrapper.text_decoder.model.layers = torch.nn.ModuleList([_MropeTestLayer().to(device="cuda", dtype=torch.bfloat16)])
    wrapper.text_decoder.model.norm = torch.nn.RMSNorm(_MropeTestAttention.hidden_size).to(
        device="cuda",
        dtype=torch.bfloat16,
    )
    wrapper.eval()

    input_ids = torch.tensor(
        [[10, 20, 22, 22, 22, 22, 21, 30, 22, 22, 22, 22, 21, 11]],
        device="cuda",
        dtype=torch.long,
    )  # [B,T]
    image_patch_indices = torch.tensor(
        [2, 3, 4, 5, 8, 9, 10, 11],
        device="cuda",
        dtype=torch.long,
    )  # [N]
    image_coords = torch.tensor(
        [
            [7, 4, 8, 0],
            [7, 4, 9, 0],
            [7, 5, 8, 0],
            [7, 5, 9, 0],
            [9, 12, 20, 0],
            [9, 12, 21, 0],
            [9, 13, 20, 0],
            [9, 13, 21, 0],
        ],
        device="cuda",
        dtype=torch.int32,
    )  # [N,4]
    prefix_position_ids = build_multimodal_rope_position_ids(
        input_ids=input_ids,
        image_patch_indices=image_patch_indices,
        image_coords=image_coords,
        segment_ids=None,
        pad_token_id=0,
        vision_token_id=22,
    )  # [3,B,T]
    next_position = int(prefix_position_ids.amax().item()) + 1
    next_position_ids = torch.full(
        (3, 1, 1),
        next_position,
        device="cuda",
        dtype=torch.long,
    )  # [3,B,1]
    prefix_embeds = torch.randn(
        1,
        input_ids.shape[1],
        _MropeTestAttention.hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
    )  # [B,T,D]
    next_token_embeds = torch.randn(
        1,
        1,
        _MropeTestAttention.hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
    )  # [B,1,D]
    chunk_embeds = torch.randn(
        1,
        2,
        _MropeTestAttention.hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
    )  # [B,C,D]
    chunk_position_ids = torch.tensor(
        [
            [[next_position, next_position + 1]],
            [[next_position, next_position + 1]],
            [[next_position, next_position + 1]],
        ],
        device="cuda",
        dtype=torch.long,
    )  # [3,B,C]
    prefix_attention_mask = torch.ones_like(input_ids, dtype=torch.long)  # [B,T]
    full_attention_mask = torch.ones(
        1,
        input_ids.shape[1] + 1,
        device="cuda",
        dtype=torch.long,
    )  # [B,T+1]

    with torch.no_grad():
        prefix_output = wrapper._forward_from_embeddings(
            text_embeds=prefix_embeds,
            attention_mask=prefix_attention_mask,
            position_ids=prefix_position_ids,
            use_cache=True,
        )
        cached_output = wrapper._forward_from_embeddings(
            text_embeds=next_token_embeds,
            attention_mask=full_attention_mask,
            position_ids=next_position_ids,
            past_key_values=prefix_output.past_key_values,
            use_cache=True,
        )
        full_output = wrapper._forward_from_embeddings(
            text_embeds=torch.cat([prefix_embeds, next_token_embeds], dim=1),  # [B,T+1,D]
            attention_mask=full_attention_mask,
            position_ids=torch.cat([prefix_position_ids, next_position_ids], dim=2),  # [3,B,T+1]
            use_cache=False,
        )
        cached_chunk_output = wrapper._forward_from_embeddings(
            text_embeds=chunk_embeds,
            position_ids=chunk_position_ids,
            past_key_values=prefix_output.past_key_values,
            use_cache=True,
        )
        full_chunk_output = wrapper._forward_from_embeddings(
            text_embeds=torch.cat([prefix_embeds, chunk_embeds], dim=1),  # [B,T+C,D]
            position_ids=torch.cat([prefix_position_ids, chunk_position_ids], dim=2),  # [3,B,T+C]
            use_cache=False,
        )

    assert torch.isfinite(cached_output.last_hidden_state).all()  # []
    assert cached_output.past_key_values[0][0].shape[-2] == input_ids.shape[1] + 1
    torch.testing.assert_close(
        cached_output.last_hidden_state,
        full_output.last_hidden_state[:, -1:, :],
        rtol=1.0e-2,
        atol=2.0e-2,
    )
    assert cached_chunk_output.past_key_values[0][0].shape[-2] == input_ids.shape[1] + 2
    torch.testing.assert_close(
        cached_chunk_output.last_hidden_state,
        full_chunk_output.last_hidden_state[:, -2:, :],
        rtol=1.0e-2,
        atol=2.0e-2,
    )
