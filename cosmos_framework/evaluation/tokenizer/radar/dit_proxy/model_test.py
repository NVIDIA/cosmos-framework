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

import pytest
import torch

from cosmos_framework.evaluation.tokenizer.radar.dit_proxy.model import (
    TinyDiTConfig,
    TinyRadarDiT,
    apply_rope,
    rope_3d,
)


def _model(channels: int = 4) -> TinyRadarDiT:
    torch.manual_seed(0)
    return TinyRadarDiT(TinyDiTConfig(latent_channels=channels, width=32, depth=2, heads=2))


@pytest.mark.L0
@pytest.mark.CPU
def test_patchify_roundtrip_and_token_layout() -> None:
    model = _model()
    x = torch.randn(2, 4, 3, 8, 6)
    tokens = model.patchify(x)
    assert tokens.shape == (2, 3 * 4 * 3, 4 * 2 * 2)
    # token 0 is frame 0, patch row 0, patch col 0: channels-major over the 2x2 patch
    assert torch.equal(tokens[0, 0].reshape(4, 2, 2), x[0, :, 0, 0:2, 0:2])
    # the last token of frame 0 is its bottom-right patch; frame 1 starts right after
    assert torch.equal(tokens[1, 4 * 3].reshape(4, 2, 2), x[1, :, 1, 0:2, 0:2])
    assert torch.equal(model.unpatchify(tokens, 3, 8, 6), x)


@pytest.mark.L0
@pytest.mark.CPU
def test_zero_initialised_output_and_per_frame_time() -> None:
    model = _model()
    x = torch.randn(1, 4, 3, 8, 8)
    t = torch.tensor([[0.0, 0.5, 0.9]])
    assert torch.count_nonzero(model(x, t)) == 0  # adaLN-zero head starts at exactly 0
    for parameter in model.parameters():  # leave the zero init, as after training
        torch.nn.init.normal_(parameter, std=0.05)
    out_a = model(x, t)
    out_b = model(x, torch.tensor([[0.0, 0.5, 0.1]]))
    assert out_a.shape == x.shape
    # changing the time of frame 2 changes every frame (joint attention) but frame 2 the most
    assert not torch.allclose(out_a[:, :, 2], out_b[:, :, 2])
    with pytest.raises(ValueError):
        model(x, torch.zeros(1, 2))


@pytest.mark.L0
@pytest.mark.CPU
def test_rope_scores_depend_only_on_relative_position() -> None:
    head_dim = 16
    angles = rope_3d(3, 4, 5, head_dim, 10000.0, torch.device("cpu")).reshape(3, 4, 5, head_dim // 2)
    torch.manual_seed(1)
    q, k = torch.randn(head_dim), torch.randn(head_dim)

    def score(a: tuple[int, int, int], b: tuple[int, int, int]) -> torch.Tensor:
        qa = apply_rope(q[None, None, None], angles[a][None])
        kb = apply_rope(k[None, None, None], angles[b][None])
        return (qa * kb).sum()

    assert torch.allclose(score((0, 1, 2), (1, 2, 4)), score((1, 2, 1), (2, 3, 3)), atol=1e-5)
    assert not torch.allclose(score((0, 1, 2), (1, 2, 4)), score((0, 1, 2), (2, 2, 4)), atol=1e-3)
