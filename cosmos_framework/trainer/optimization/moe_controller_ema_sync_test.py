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


from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.trainer.optimization.moe_controller import build_moe_controller_callbacks


@pytest.mark.L0
@pytest.mark.CPU
def test_generation_moe_ema_helpers_copy_persistent_buffer_values(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Router(torch.nn.Module):
        input_centering: str

        def __init__(self, router_bias: torch.Tensor) -> None:  # router_bias: [D]
            super().__init__()
            self.input_centering = "ema"
            self.register_buffer("router_bias", router_bias)  # [D]

    class _GenerationBlock(torch.nn.Module):
        aux_loss_free_load_balancing_config: SimpleNamespace
        cosine_router: _Router

        def __init__(
            self,
            expert_bias: torch.Tensor,  # [E]
            router_bias: torch.Tensor,  # [D]
        ) -> None:
            super().__init__()
            self.aux_loss_free_load_balancing_config = SimpleNamespace(enabled=True)
            self.register_buffer("expert_bias", expert_bias)  # [E]
            self.cosine_router = _Router(router_bias)

    source_net = torch.nn.Module()
    target_net = torch.nn.Module()
    source_block = _GenerationBlock(
        expert_bias=torch.tensor([1.0, -2.0]),  # [E]
        router_bias=torch.tensor([3.0, -4.0, 5.0]),  # [D]
    )
    target_block = _GenerationBlock(
        expert_bias=torch.zeros(2),  # [E]
        router_bias=torch.zeros(3),  # [D]
    )

    def iter_generation_moe_blocks(net: torch.nn.Module) -> Iterator[tuple[str, _GenerationBlock]]:
        block = source_block if net is source_net else target_block
        yield "language_model.moe_gen.0", block

    _, _, sync_expert_biases_to_ema, sync_router_biases_to_ema = build_moe_controller_callbacks(
        iter_generation_moe_blocks
    )

    sync_expert_biases_to_ema(net=source_net, net_ema=target_net)
    sync_router_biases_to_ema(net=source_net, net_ema=target_net)

    torch.testing.assert_close(target_block.expert_bias, source_block.expert_bias)
    torch.testing.assert_close(target_block.cosine_router.router_bias, source_block.cosine_router.router_bias)
    assert tuple(target_block.state_dict()) == ("expert_bias", "cosine_router.router_bias")
