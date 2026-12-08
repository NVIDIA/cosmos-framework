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

"""MoTPipeline.seeded_vision_item_encode on a stub owner whose item encode samples a posterior."""

from types import MethodType, SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _owner() -> SimpleNamespace:
    owner = SimpleNamespace(tokenizer_vision_gen=None, tensor_kwargs_fp32={"device": "cpu"}, fail_on=None)

    def encode_item(self: Any, state: torch.Tensor, *, num_views: int) -> torch.Tensor:  # [1,C,T,H,W]
        del num_views
        if self.fail_on is not None and float(state.flatten()[0]) == self.fail_on:
            raise RuntimeError("synthetic tokenizer failure")
        return state.float() + torch.randn_like(state.float())  # [1,C,T,H,W]

    owner._encode_vision_item = MethodType(encode_item, owner)
    for name in (
        "seeded_vision_item_encode",
        "_encode_vision_x0_tokens",
        "_encode_seeded_vision_items",
        "_vision_item_seed_device",
        "_vision_prefix_encode_applicable",
    ):
        setattr(owner, name, MethodType(getattr(MoTPipeline, name), owner))
    return owner


def _item(value: float) -> torch.Tensor:
    return torch.full((1, 1, 1, 1, 1), value)  # [1,C,T,H,W]


def test_seeded_items_are_batch_invariant_and_leave_the_caller_rng() -> None:
    owner = _owner()
    samples = [[_item(10.0), _item(11.0)], [_item(20.0)], [_item(30.0), _item(31.0), _item(32.0)]]
    seeds = [101, 202, 303]

    def encode(order: list[int]) -> list[torch.Tensor]:
        items = [item for index in order for item in samples[index]]
        with owner.seeded_vision_item_encode(lambda sample, item: seeds[order[sample]] * 1000 + item):
            return owner._encode_vision_x0_tokens(items, [len(samples[index]) for index in order], None)

    torch.manual_seed(999)
    rng = torch.random.get_rng_state()  # [RNG]
    full = encode([0, 1, 2])
    assert torch.equal(torch.random.get_rng_state(), rng)
    reordered = encode([2, 0, 1])
    split = [latent for index in range(3) for latent in encode([index])]
    for actual, expected in zip(reordered + split, full[3:] + full[:3] + full, strict=True):
        assert torch.equal(actual, expected)
