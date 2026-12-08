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

"""Exercise the decoder adapter with real compilation and CPU router statistics."""

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict
from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import Qwen3VLMoeTextConfig
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
    Qwen3VLMoeTextDecoderLayer,
    Qwen3VLMoeTextSparseMoeBlock,
)

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.model.common.load_balancing_stats import LBLMetadata
from cosmos_framework.model.reasoner.hf_model import HFModel
from cosmos_framework.model.reasoner.parallelize import apply_compile, parallelize
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.runtime.manifests.reasoner import build_hf_model

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


class _CpuRouter(Qwen3VLMoeTextSparseMoeBlock):
    """Small differentiable expert stand-in; the production grouped GEMMs require CUDA.

    Its forward returns statistics explicitly without publishing them on the module.
    """

    gate: nn.Linear
    proj: nn.Linear
    lbl_metadata: LBLMetadata | None
    token_mask: torch.Tensor

    def __init__(self, hidden_size: int) -> None:
        nn.Module.__init__(self)
        self.gate = nn.Linear(hidden_size, 4, bias=False)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lbl_metadata = None
        self.token_mask = torch.ones(1, dtype=torch.bool)  # [1], replaced before forward

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B,T,D]
    ) -> tuple[torch.Tensor, LBLMetadata]:
        flat = hidden_states.flatten(0, 1)  # [B*T,D]
        probabilities = self.gate(flat).softmax(-1)  # [B*T,E]
        indices = probabilities.topk(2, dim=-1).indices  # [B*T,K]
        weights = self.token_mask.float()  # [B*T]
        counts = torch.zeros(4, dtype=torch.int64, device=flat.device).scatter_add(
            0, indices.flatten(), weights.long().unsqueeze(1).expand_as(indices).flatten()
        )  # [E]
        token_count = weights.sum().reshape(1)  # [1]
        probability_mean = (probabilities * weights.unsqueeze(1)).sum(0) / token_count.clamp_min(1)  # [E]
        metadata = LBLMetadata(
            counts,
            token_count.long(),  # [1]
            probability_mean,
            torch.full((1,), 2, dtype=torch.int64, device=flat.device),  # [1]
        )
        output = self.proj(hidden_states) * self.token_mask.reshape(hidden_states.shape[:2]).unsqueeze(-1)  # [B,T,D]
        return output, metadata


def _decoder() -> Qwen3VLMoeTextDecoderLayer:
    config = Qwen3VLMoeTextConfig(
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        use_cache=False,
    )
    config._attn_implementation = "sdpa"
    decoder = Qwen3VLMoeTextDecoderLayer(config, layer_idx=0)
    decoder.mlp = _CpuRouter(config.hidden_size)
    return decoder.train()


def _auxiliary_loss(metadata: LBLMetadata) -> torch.Tensor:  # returns []
    fractions = metadata.num_tokens_per_expert.float() / (metadata.num_tokens * metadata.top_k)  # [E]
    return 0.008 * fractions.numel() * (fractions * metadata.mean_router_prob_per_expert).sum()  # []


def _hf_model(root: nn.Module, model_type: str = "qwen3_vl_moe") -> HFModel:
    """Run real model setup; the CPU router already supplies the grouped-MM output contract."""
    config = SimpleNamespace(model_type=model_type, vision_config=SimpleNamespace())
    with (
        patch(
            "cosmos_framework.runtime.manifests.reasoner.AutoConfig.from_pretrained",
            return_value=config,
        ),
        patch(
            "cosmos_framework.runtime.manifests.reasoner.AutoModelForImageTextToText.from_config",
            return_value=root,
        ),
        patch(
            "cosmos_framework.runtime.manifests.reasoner_patches.patch_qwen3_vl_moe_grouped_mm_experts",
            return_value=1,
        ),
    ):
        return build_hf_model("cpu-test-model", dtype=torch.float32, attn_implementation="sdpa")


@pytest.mark.parametrize(
    "ac_mode,compile_enabled",
    [("none", True), ("full", True), ("selective", True), ("none", False), ("full", False), ("full", None)],
)
def test_compiled_decoder_adapter_preserves_auxiliary_gradients_and_does_not_restash(
    ac_mode: str, compile_enabled: bool | None
) -> None:
    torch.manual_seed(7)
    reference = _decoder()
    decoder = copy.deepcopy(reference)
    reference_metadata: list[LBLMetadata] = []

    def capture_reference_metadata(
        module: nn.Module,
        inputs: tuple[torch.Tensor, ...],  # [B,T,D]
        output: tuple[torch.Tensor, LBLMetadata],  # [B,T,D], statistics
    ) -> None:
        reference_metadata.append(output[1])

    # Keep HF's original decoder as the independent numerical reference; capture the
    # statistics it discards without changing its forward or the production MoE contract.
    reference.mlp.register_forward_hook(capture_reference_metadata)
    saved = get_model_state_dict(reference)
    root = nn.Module()
    root._no_split_modules = ["Qwen3VLMoeTextDecoderLayer"]
    root.layers = nn.ModuleList([decoder])
    model = _hf_model(root)
    compile_config = None if compile_enabled is None else CompileConfig(enabled=compile_enabled, compile_dynamic=True)
    if not compile_enabled:
        original_slots = [(root.layers, "0", decoder)]
        assert apply_compile(original_slots, compile_config) is original_slots
    # FSDP requires a distributed process group; keep every preceding production pass real.
    with (
        patch("cosmos_framework.model.reasoner.parallelize.apply_fsdp"),
        patch(
            "cosmos_framework.model.reasoner.parallelize.torch.compile", wraps=torch.compile
        ) as compiler,
    ):
        parallelize(
            model,
            ParallelDims(world_size=1, dp_shard=1, dp_replicate=1),
            ParallelismConfig(),
            "float32",
            ActivationCheckpointingConfig(mode=ac_mode),
            compile_config,
        )
        if compile_enabled:
            compiler.assert_called_once()
            assert compiler.call_args.kwargs["fullgraph"] is True, "MoE decoders must forbid eager graph-break fallback"
        else:
            compiler.assert_not_called()
    module = root.layers[0]
    assert get_model_state_dict(module).keys() == saved.keys()
    set_model_state_dict(module, saved)

    # Different lengths and padding across steps exercise masks changing after compilation.
    for tokens, real_tokens in ((8, 6), (12, 7)):
        reference.zero_grad(set_to_none=True)
        module.zero_grad(set_to_none=True)
        mask = torch.arange(tokens) < real_tokens  # [T]
        reference.mlp.token_mask = mask
        decoder.mlp.token_mask = mask
        inputs = torch.randn(1, tokens, 32, requires_grad=True)  # [B,T,D]
        compiled_inputs = inputs.detach().clone().requires_grad_()  # [B,T,D]
        positions = (torch.ones(1, tokens, 8), torch.zeros(1, tokens, 8))  # 2x[B,T,head_dim]
        expected = reference(inputs, position_embeddings=positions)  # [B,T,D]
        actual = module(compiled_inputs, position_embeddings=positions)  # [B,T,D]
        torch.testing.assert_close(actual, expected)
        expected_metadata = reference_metadata.pop()
        actual_metadata = decoder.mlp.lbl_metadata
        assert expected_metadata is not None and actual_metadata is not None
        for field in ("num_tokens_per_expert", "num_tokens", "mean_router_prob_per_expert", "top_k"):
            torch.testing.assert_close(getattr(actual_metadata, field), getattr(expected_metadata, field))
        assert actual_metadata.num_tokens.item() == real_tokens
        expected_auxiliary = _auxiliary_loss(expected_metadata)  # []
        actual_auxiliary = _auxiliary_loss(actual_metadata)  # []
        # Match the collector's pop before backward; any recompute publication is a leak.
        decoder.mlp.lbl_metadata = None
        (expected.square().mean() + expected_auxiliary).backward()
        (actual.square().mean() + actual_auxiliary).backward()
        assert decoder.mlp.lbl_metadata is None
        assert decoder.mlp.gate.weight.grad is not None
        assert decoder.mlp.gate.weight.grad.norm() > 0, "the auxiliary output must train the router"
        torch.testing.assert_close(compiled_inputs.grad, inputs.grad)
        for name, parameter in decoder.named_parameters():
            torch.testing.assert_close(parameter.grad, reference.get_parameter(name).grad, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("model_type", ["qwen3_vl", "qwen3_vl_moe"])
def test_model_hook_preserves_dense_decoder_interface_and_compile_policy(model_type: str) -> None:
    decoder = _decoder()
    decoder.mlp = nn.Linear(32, 32, bias=False)
    root = nn.Module()
    root._no_split_modules = ["Qwen3VLMoeTextDecoderLayer"]
    root.layers = nn.ModuleList([decoder])
    inputs = torch.randn(1, 8, 32)  # [B,T,D]
    positions = (torch.ones(1, 8, 8), torch.zeros(1, 8, 8))  # 2x[B,T,head_dim]
    expected = decoder(inputs, position_embeddings=positions)  # [B,T,D]

    with (
        patch("cosmos_framework.model.reasoner.parallelize.apply_fsdp"),
        patch(
            "cosmos_framework.model.reasoner.parallelize.torch.compile", wraps=torch.compile
        ) as compiler,
    ):
        parallelize(
            _hf_model(root, model_type),
            ParallelDims(world_size=1, dp_shard=1, dp_replicate=1),
            ParallelismConfig(),
            "float32",
            ActivationCheckpointingConfig(mode="full"),
            CompileConfig(enabled=True),
        )
        compiler.assert_called_once()
        assert compiler.call_args.kwargs["fullgraph"] is False

    actual = root.layers[0](inputs, position_embeddings=positions)  # [B,T,D]
    torch.testing.assert_close(actual, expected)
