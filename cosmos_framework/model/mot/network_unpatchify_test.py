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

"""Unpatchify must match the per-item slice-and-scatter implementation exactly."""

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytest.importorskip("transformers", reason="Cosmos3 network tests require transformers.")

from cosmos_framework.model.mot.network import Cosmos3VFMNetwork  # noqa: E402

_LATENT_CHANNEL = 3
_PATCH = (2, 2)
# (frames, original height, original width, conditioned frames)
_ITEMS = [
    (3, 4, 6, set()),  # fully noisy, no padding: direct path
    (4, 5, 3, set()),  # fully noisy, cropped padding
    (5, 4, 4, {0, 2}),  # partially conditioned
    (2, 2, 2, {0, 1}),  # fully conditioned: no packed rows
    (1, 6, 2, set()),  # single noisy frame
    (3, 3, 5, {1}),  # conditioned and padded
]


def _reference_unpatchify(
    packed_mse_preds: torch.Tensor,  # [N,ph*pw*C]
    token_shapes: list[tuple[int, int, int]],
    noisy_frame_indexes: list[torch.Tensor],  # list[[T_noisy]]
    original_latent_shapes: list[tuple[int, int, int]],
) -> list[torch.Tensor]:  # list[[1,C,T,H,W]]
    """The previous implementation: slice each item, then scatter its noisy frames into zeros."""
    ph, pw = _PATCH
    outputs = []
    start = 0
    for i, (t_c, _, _) in enumerate(token_shapes):
        _, h_orig, w_orig = original_latent_shapes[i]
        h_patches = math.ceil(h_orig / ph)
        w_patches = math.ceil(w_orig / pw)
        t_n = len(noisy_frame_indexes[i])
        output = torch.zeros(
            (_LATENT_CHANNEL, t_c, h_orig, w_orig), device=packed_mse_preds.device, dtype=packed_mse_preds.dtype
        )  # [C,T,H,W]
        count = t_n * h_patches * w_patches
        if count > 0:
            patches = packed_mse_preds[start : start + count].reshape(
                t_n, h_patches, w_patches, ph, pw, _LATENT_CHANNEL
            )  # [T_n,h,w,ph,pw,C]
            latent = torch.einsum("thwpqc->cthpwq", patches).reshape(
                _LATENT_CHANNEL, t_n, h_patches * ph, w_patches * pw
            )  # [C,T_n,H_pad,W_pad]
            output[:, noisy_frame_indexes[i]] = latent[:, :, :h_orig, :w_orig]
            start += count
        outputs.append(output.unsqueeze(0))
    return outputs


def _inputs(device: str, dtype: torch.dtype, extra_rows: int) -> dict[str, Any]:
    ph, pw = _PATCH
    token_shapes = [(t, math.ceil(h / ph), math.ceil(w / pw)) for t, h, w, _ in _ITEMS]
    noisy = [
        torch.tensor([frame for frame in range(t) if frame not in conditioned], dtype=torch.long, device=device)
        for t, _, _, conditioned in _ITEMS
    ]  # list[[T_noisy]]
    rows = sum(len(indexes) * h * w for indexes, (_, h, w) in zip(noisy, token_shapes, strict=True)) + extra_rows
    generator = torch.Generator().manual_seed(1708)
    packed = torch.randn(rows, ph * pw * _LATENT_CHANNEL, generator=generator).to(device=device, dtype=dtype)
    return {
        "packed_mse_preds": packed.requires_grad_(),  # [N,ph*pw*C]
        "token_shapes_vision": token_shapes,
        "noisy_frame_indexes_vision": noisy,
        "original_latent_shapes": [(t, h, w) for t, h, w, _ in _ITEMS],
    }


def _network() -> Any:
    return SimpleNamespace(latent_patch_size=_PATCH, latent_channel=_LATENT_CHANNEL)


def _devices() -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("extra_rows", [0, 3])
def test_unpatchify_matches_per_item_scatter(device: str, dtype: torch.dtype, extra_rows: int) -> None:
    inputs = _inputs(device, dtype, extra_rows)
    reference_packed = inputs["packed_mse_preds"].detach().clone().requires_grad_()
    actual = Cosmos3VFMNetwork.unpatchify_and_unpack_latents(_network(), **inputs)
    expected = _reference_unpatchify(
        reference_packed,
        inputs["token_shapes_vision"],
        inputs["noisy_frame_indexes_vision"],
        inputs["original_latent_shapes"],
    )
    assert len(actual) == len(expected)
    for output, expected_output in zip(actual, expected, strict=True):
        assert output.shape == expected_output.shape and output.dtype == expected_output.dtype
        assert output.is_contiguous()
        assert torch.equal(output, expected_output)
    # Distinct upstream gradients per item and element expose any misrouted row.
    upstream = [torch.randn_like(output) for output in expected]  # list[[1,C,T,H,W]]
    (gradient,) = torch.autograd.grad(
        sum((output * weight).sum() for output, weight in zip(actual, upstream, strict=True)),
        inputs["packed_mse_preds"],
    )  # [N,ph*pw*C]
    (expected_gradient,) = torch.autograd.grad(
        sum((output * weight).sum() for output, weight in zip(expected, upstream, strict=True)), reference_packed
    )  # [N,ph*pw*C]
    assert torch.equal(gradient, expected_gradient)


@pytest.mark.L0
@pytest.mark.CPU
def test_unpatchify_traces_as_one_graph() -> None:
    """``compiled_region="all"`` compiles the decode path with fullgraph=True and dynamic shapes."""
    inputs = _inputs("cpu", torch.float32, extra_rows=0)
    network = _network()

    def unpatchify(packed: torch.Tensor) -> list[torch.Tensor]:  # [N,ph*pw*C] -> list[[1,C,T,H,W]]
        return Cosmos3VFMNetwork.unpatchify_and_unpack_latents(
            network,
            packed,
            inputs["token_shapes_vision"],
            inputs["noisy_frame_indexes_vision"],
            inputs["original_latent_shapes"],
        )

    compiled = torch.compile(unpatchify, backend="aot_eager", fullgraph=True, dynamic=True)
    packed = inputs["packed_mse_preds"].detach()
    for output, expected in zip(compiled(packed), unpatchify(packed), strict=True):
        assert torch.equal(output, expected)
