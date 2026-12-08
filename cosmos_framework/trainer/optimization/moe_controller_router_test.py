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


import pytest
import torch

from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeTextConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.cosine_router_test import (
    _make_config,
    _router_logits,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import (
    CosineRouterConfig,
    Qwen3VLMoeTextSparseMoeBlock,
)
from cosmos_framework.trainer.optimization.moe_controller import update_router_bias

# Fast, CPU-only routing-math tests: run on every commit.
pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("use_cosine_similarity", [False, True])
def test_update_router_bias_ema_step_tracks_batch_mean(use_cosine_similarity: bool) -> None:
    """update_router_bias() applies the EMA of the accumulated global batch mean and resets
    the accumulators; a second step continues the EMA from the first value."""
    torch.manual_seed(0)
    config = _make_config()
    block = Qwen3VLMoeTextSparseMoeBlock(
        config,
        cosine_router_config=CosineRouterConfig(
            use_cosine_similarity=use_cosine_similarity,
            input_centering="ema",
            ema_momentum=0.9,
        ),
    )
    block.train()

    x1 = torch.randn(48, config.hidden_size)
    _router_logits(block, x1)
    update_router_bias(block, device_mesh=None)  # single-process: no cross-rank reduce
    # router_bias = m·0 + (1-m)·mean(x1) with m=0.9.
    torch.testing.assert_close(block.cosine_router.router_bias, 0.1 * x1.mean(dim=0), atol=1e-5, rtol=1e-5)
    # Accumulators reset after the update.
    assert block.cosine_router.router_bias_count.item() == 0
    torch.testing.assert_close(block.cosine_router.router_bias_sum, torch.zeros(config.hidden_size))

    prev = block.cosine_router.router_bias.clone()
    x2 = torch.randn(48, config.hidden_size)
    _router_logits(block, x2)
    update_router_bias(block, device_mesh=None)
    expected = 0.9 * prev + 0.1 * x2.mean(dim=0)
    torch.testing.assert_close(block.cosine_router.router_bias, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped_mm experts require CUDA")
def test_cosine_router_ema_bias_forward_backward_and_update() -> None:
    """Full-block forward+backward on GPU with cosine_router AND the EMA de-sink bias in
    train mode: covers the grouped_mm expert path, that forward accumulates the token stats,
    that the buffer is gradient-free while log_temperature still gets a finite gradient, and
    that update_router_bias moves the buffer toward the batch mean."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    config = Qwen3VLMoeTextConfig(
        hidden_size=512,
        moe_intermediate_size=256,
        num_experts=16,
        num_experts_per_tok=4,
        hidden_act="silu",
    )
    block = Qwen3VLMoeTextSparseMoeBlock(
        config,
        noisy_gating=True,
        cosine_router_config=CosineRouterConfig(
            use_cosine_similarity=True,
            input_centering="ema",
            ema_momentum=0.9,
        ),
    )
    block.init_weights()
    block = block.to(device=device, dtype=torch.bfloat16)
    block.train()
    assert block.cosine_router.input_centering == "ema"

    hidden_states = torch.randn(512, config.hidden_size, device=device, dtype=torch.bfloat16)
    # Large token-constant offset the EMA de-sink is meant to track/remove.
    sink = torch.randn(1, config.hidden_size, device=device, dtype=torch.bfloat16) * 20.0
    hidden_states = hidden_states + sink

    routed_out, metadata = block(hidden_states)
    assert routed_out.shape == hidden_states.shape
    assert torch.isfinite(routed_out.float()).all()
    assert metadata.num_tokens_per_expert.sum().item() == 512 * config.num_experts_per_tok
    # forward accumulated the local token stats for the deferred EMA step.
    assert block.cosine_router.router_bias_count.item() == 512

    routed_out.float().square().mean().backward()
    # Buffer is gradient-free; the temperature parameter still learns.
    assert getattr(block.cosine_router.router_bias, "grad", None) is None
    assert block.cosine_router.log_temperature.grad is not None
    assert torch.isfinite(block.cosine_router.log_temperature.grad).all()

    # The EMA update moves the buffer toward the accumulated batch mean (which carries the sink).
    # (The block was cast to bf16 here, so compare in fp32 — real fp32-master training keeps the
    # buffer in fp32 and accumulates exactly.)
    expected_mean = hidden_states.to(torch.float32).sum(dim=0) / 512
    update_router_bias(block, device_mesh=None)
    torch.testing.assert_close(block.cosine_router.router_bias.float(), 0.1 * expected_mean, atol=1e-1, rtol=2e-2)
    assert block.cosine_router.router_bias_count.item() == 0
    # The buffer now points along the sink direction it will subtract at inference.
    cos = torch.nn.functional.cosine_similarity(
        block.cosine_router.router_bias.float(),
        sink.squeeze(0).float(),
        dim=0,
    )
    assert cos.item() > 0.5
