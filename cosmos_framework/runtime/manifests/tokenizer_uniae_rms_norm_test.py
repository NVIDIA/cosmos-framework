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

"""Correctness tests for the opt-in native Nemotron RMSNorm forward."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import AutoencoderKLConfig
from cosmos_framework.runtime.manifests.tokenizer_uniae_text import (
    NEMOTRON_2B_SPEC,
    PACKED_ATTENTION_BACKEND_SDPA,
    TextDecoderWrapper,
    _forward_nemotron_native_rms_norm,
    _install_nemotron_native_rms_norm,
)

pytestmark = pytest.mark.L1


class CosmosNemotronRMSNorm(torch.nn.Module):
    """Minimal copy of the pinned Hugging Face remote-code RMSNorm contract."""

    weight: torch.nn.Parameter
    variance_epsilon: float

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))  # [D]
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:  # hidden_states: [B,T,D]
        """Match the pinned remote implementation, including affine ordering."""
        input_dtype = hidden_states.dtype
        hidden_states_float = hidden_states.float()  # [B,T,D]
        variance = hidden_states_float.pow(2).mean(dim=-1, keepdim=True)  # [B,T,1]
        normalized = hidden_states_float * torch.rsqrt(variance + self.variance_epsilon)  # [B,T,D]
        return self.weight * normalized.to(input_dtype)  # [B,T,D]


class _DecoderLayer(torch.nn.Module):
    """Expose the two norm sites required by one Nemotron layer."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.input_layernorm = CosmosNemotronRMSNorm(hidden_size, eps)
        self.post_attention_layernorm = CosmosNemotronRMSNorm(hidden_size, eps)


class _Backbone(torch.nn.Module):
    """Expose the pinned layer list and final norm."""

    def __init__(self, hidden_size: int, eps: float, num_layers: int) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_DecoderLayer(hidden_size, eps) for _ in range(num_layers)])
        self.norm = CosmosNemotronRMSNorm(hidden_size, eps)


class _CausalLM(torch.nn.Module):
    """Minimal causal LM exposing the validated topology and config."""

    def __init__(self, hidden_size: int = 16, eps: float = 1e-5, num_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="cosmos_nemotron",
            architectures=["CosmosNemotronForCausalLM"],
            hidden_size=hidden_size,
            rms_norm_eps=eps,
        )
        self.model = _Backbone(hidden_size, eps, num_layers)


def _norms(model: _CausalLM) -> list[CosmosNemotronRMSNorm]:
    """Return every validated norm in execution order."""
    norms: list[CosmosNemotronRMSNorm] = []
    for layer in model.model.layers:
        assert isinstance(layer, _DecoderLayer)
        norms.extend((layer.input_layernorm, layer.post_attention_layernorm))
    norms.append(model.model.norm)
    return norms


def _relative_l2(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    """Return a float32 relative L2 error."""
    reference_float = reference.float()  # [*S]
    difference = candidate.float() - reference_float  # [*S]
    denominator = torch.linalg.vector_norm(reference_float).clamp_min(torch.finfo(torch.float32).tiny)  # []
    return float((torch.linalg.vector_norm(difference) / denominator).item())


@pytest.mark.CPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_rms_norm_is_cpu_exact(dtype: torch.dtype) -> None:
    """Preserve output, input gradient, and weight gradient on CPU."""
    torch.manual_seed(19)
    reference = _CausalLM(hidden_size=32, num_layers=1).to(dtype=dtype)
    candidate = _CausalLM(hidden_size=32, num_layers=1).to(dtype=dtype)
    with torch.no_grad():
        reference.model.layers[0].input_layernorm.weight.copy_(
            torch.randn_like(reference.model.layers[0].input_layernorm.weight)
        )
    candidate.load_state_dict(reference.state_dict())
    assert _install_nemotron_native_rms_norm(candidate) == 3

    reference_input = torch.randn(2, 11, 32, dtype=dtype, requires_grad=True)  # [B,T,D]
    candidate_input = reference_input.detach().clone().requires_grad_(True)  # [B,T,D]
    output_gradient = torch.randn_like(reference_input)  # [B,T,D]
    reference_norm = reference.model.layers[0].input_layernorm
    candidate_norm = candidate.model.layers[0].input_layernorm
    reference_output = reference_norm(reference_input)  # [B,T,D]
    candidate_output = candidate_norm(candidate_input)  # [B,T,D]
    reference_output.backward(output_gradient)
    candidate_output.backward(output_gradient)

    assert torch.equal(candidate_output, reference_output)
    assert reference_input.grad is not None and candidate_input.grad is not None
    assert reference_norm.weight.grad is not None and candidate_norm.weight.grad is not None
    assert torch.equal(candidate_input.grad, reference_input.grad)
    assert torch.equal(candidate_norm.weight.grad, reference_norm.weight.grad)


@pytest.mark.CPU
def test_native_rms_norm_preserves_state_and_is_default_off() -> None:
    """Install instance-local forwards without changing checkpoint identities."""
    model = _CausalLM(hidden_size=8, num_layers=2)
    norm_ids = [id(norm) for norm in _norms(model)]
    parameter_ids = {name: id(parameter) for name, parameter in model.named_parameters()}
    state = {name: value.clone() for name, value in model.state_dict().items()}  # values: [D]
    assert _install_nemotron_native_rms_norm(model) == 5
    assert [id(norm) for norm in _norms(model)] == norm_ids
    assert {name: id(parameter) for name, parameter in model.named_parameters()} == parameter_ids
    for name, value in model.state_dict().items():
        assert torch.equal(value, state[name])
    for norm in _norms(model):
        assert isinstance(norm.forward, partial)
        assert norm.forward.func is _forward_nemotron_native_rms_norm

    assert AutoencoderKLConfig().text_decoder_natten_native_rms_norm is False
    with pytest.raises(ValueError, match="requires the NATTEN packed attention backend"):
        TextDecoderWrapper(
            family_spec=NEMOTRON_2B_SPEC,
            packed_attention_backend=PACKED_ATTENTION_BACKEND_SDPA,
            natten_native_rms_norm=True,
        )


@pytest.mark.CPU
def test_native_rms_norm_fails_closed_on_remote_contract_change() -> None:
    """Reject extra remote module state instead of silently changing arithmetic."""
    model = _CausalLM(hidden_size=8, num_layers=1)
    model.model.layers[0].post_attention_layernorm.register_buffer("unexpected", torch.ones(1))
    with pytest.raises(ValueError, match="incompatible norm indices"):
        _install_nemotron_native_rms_norm(model)


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for BF16 RMSNorm characterization")
def test_native_rms_norm_bf16_cuda_error_is_bounded() -> None:
    """Bound native CUDA reduction-order differences at production width."""
    torch.manual_seed(23)
    reference = _CausalLM(hidden_size=2048, num_layers=1).to(device="cuda", dtype=torch.bfloat16)
    candidate = _CausalLM(hidden_size=2048, num_layers=1).to(device="cuda", dtype=torch.bfloat16)
    candidate.load_state_dict(reference.state_dict())
    assert _install_nemotron_native_rms_norm(candidate) == 3
    reference_input = torch.randn(2, 257, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    candidate_input = reference_input.detach().clone().requires_grad_(True)  # [B,T,D]
    output_gradient = torch.randn_like(reference_input)  # [B,T,D]
    reference_norm = reference.model.layers[0].input_layernorm
    candidate_norm = candidate.model.layers[0].input_layernorm
    reference_output = reference_norm(reference_input)  # [B,T,D]
    candidate_output = candidate_norm(candidate_input)  # [B,T,D]
    reference_output.backward(output_gradient)
    candidate_output.backward(output_gradient)

    assert reference_input.grad is not None and candidate_input.grad is not None
    assert reference_norm.weight.grad is not None and candidate_norm.weight.grad is not None
    assert _relative_l2(reference_output, candidate_output) < 0.01
    assert _relative_l2(reference_input.grad, candidate_input.grad) < 0.01
    assert _relative_l2(reference_norm.weight.grad, candidate_norm.weight.grad) < 0.01
