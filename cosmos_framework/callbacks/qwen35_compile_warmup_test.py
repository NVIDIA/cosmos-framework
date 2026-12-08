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

"""Warmup preserves training state while covering every configured bucket."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cosmos_framework.callbacks.qwen35_compile_warmup import (
    Qwen35CompileWarmup,
    warmup_caption_kernels,
)
from cosmos_framework.configs.base.defaults.reasoner_policy import PolicyConfig, VLMModelConfig
from cosmos_framework.contracts.training import Qwen35CaptionLoss

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


class _CaptionModel(nn.Module):
    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(3))
        self.hf_config = SimpleNamespace(model_type="qwen3_5", text_config=SimpleNamespace(pad_token_id=0))
        self.lengths: list[int] = []
        self.fail = fail

    def forward(self, input_ids, labels, attention_mask, mm_token_type_ids):
        self.lengths.append(input_ids.shape[-1])
        assert self.training
        assert (labels[:, :-1] == -100).all() and (labels[:, -1] == 0).all()
        assert attention_mask.all() and not mm_token_type_ids.any()
        loss = self.weight.square().sum() + torch.rand(())
        if self.fail and len(self.lengths) == 2:
            raise RuntimeError("intentional failure")
        return Qwen35CaptionLoss(loss, None)


def test_warmup_preserves_parameters_rng_and_optimizer() -> None:
    model = _CaptionModel().eval()
    optimizer = torch.optim.AdamW(model.parameters())
    expected = model.weight.detach().clone()
    rng = torch.get_rng_state().clone()
    warmup_caption_kernels(model, max_length=64, bucket_multiple=16)
    assert model.lengths == [64, 48, 32, 16]
    torch.testing.assert_close(model.weight, expected, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), rng)
    assert model.weight.grad is None and not optimizer.state and not model.training


def test_warmup_cleans_up_on_failure() -> None:
    model = _CaptionModel(fail=True).eval()
    rng = torch.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="intentional"):
        warmup_caption_kernels(model, 64, 16)
    assert model.weight.grad is None and not model.training
    assert torch.equal(torch.get_rng_state(), rng)


def test_warmup_can_be_disabled() -> None:
    Qwen35CompileWarmup(enabled=False).on_train_start(None)


@pytest.mark.parametrize("maximum,bucket", [(64, 0), (64, 1), (65, 16), (16, 32)])
def test_warmup_rejects_shapes_that_do_not_match_training(maximum: int, bucket: int) -> None:
    with pytest.raises(ValueError, match="multiple"):
        warmup_caption_kernels(_CaptionModel(), maximum, bucket)


@pytest.mark.parametrize("fused", [False, True])
def test_default_warmup_callback_follows_fused_loss_policy(fused: bool) -> None:
    inner = _CaptionModel().eval()
    model = SimpleNamespace(model=inner, config=VLMModelConfig(policy=PolicyConfig(enable_fused_weighted_ce=fused)))
    expected = inner.weight.detach().clone()
    rng = torch.get_rng_state().clone()
    Qwen35CompileWarmup(max_length=64, bucket_multiple=16).on_train_start(model)
    assert inner.lengths == ([64, 48, 32, 16] if fused else [])
    torch.testing.assert_close(inner.weight, expected, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), rng)
    assert inner.weight.grad is None and not inner.training
