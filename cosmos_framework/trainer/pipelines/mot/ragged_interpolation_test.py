# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Rectified-flow interpolation and casts preserve eager arithmetic."""

import pytest
import torch

from cosmos_framework.trainer.pipelines.mot.ragged_interpolation import (
    interpolate_and_cast,
    ragged_frame_sigmas,
)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ragged_interpolation_shapes_conditioning_and_rounding(dtype: torch.dtype) -> None:
    shapes = [(1, 2, 3, 4, 4), (3, 8), (2, 3), (0, 4)]
    noise = [torch.randn(shape) for shape in shapes]  # list[[*shape]]
    clean = [torch.randn(shape) for shape in shapes]  # list[[*shape]]
    sigma = [
        torch.tensor([0.0, 0.3, 1.0]).view(3, 1, 1),
        torch.tensor([[0.0], [0.3], [1.0]]),
        torch.tensor([[0.0, 0.3, 1.0]]),
        torch.zeros(0, 1),
    ]  # list[[*sigma_shape]]
    xt, vt = interpolate_and_cast(noise, clean, sigma, dtype)
    for n, c, t, x, v in zip(noise, clean, sigma, xt, vt, strict=True):
        torch.testing.assert_close(x, (n * t + c * (1 - t)).to(dtype), rtol=0, atol=0)
        torch.testing.assert_close(v, n - c, rtol=0, atol=0)


@pytest.mark.L1
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused interpolation parity")
def test_cuda_ragged_interpolation() -> None:
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for layout in ("grid", "action", "sound"):
            shapes = {
                "grid": [(1, 3, 2, 8, 8), (1, 3, 4, 16, 8)],
                "action": [(2, 17), (4, 32)],
                "sound": [(3, 2), (5, 4)],
            }[layout]
            noise = [torch.randn(shape, device="cuda") for shape in shapes]  # list[[*shape]]
            clean = [torch.randn_like(value) for value in noise]  # list[[*shape]]
            sigmas = [
                torch.rand(
                    (frames, 1, 1) if layout == "grid" else (frames, 1) if layout == "action" else (1, frames),
                    device="cuda",
                )
                for frames in (2, 4)
            ]  # list[[*sigma_shape]]
            xt, vt = interpolate_and_cast(noise, clean, sigmas, dtype)
            for n, c, t, x, v in zip(noise, clean, sigmas, xt, vt, strict=True):
                torch.testing.assert_close(x, (n * t + c * (1 - t)).to(dtype), atol=0, rtol=0)
                torch.testing.assert_close(v, n - c, atol=0, rtol=0)


def _per_item_sigmas(
    sigmas: torch.Tensor, masks: list[torch.Tensor], frames: list[int] | None
) -> list[torch.Tensor]:  # [N,K], list[[T_i,1,...]] -> list[[T_i,1,...]]
    trailing = (1,) * (masks[0].ndim - 1)
    return [
        sigmas[i].view(-1, *trailing)[: frames[i] if frames is not None else None] * (1.0 - mask)
        for i, mask in enumerate(masks)
    ]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.GPU)])
def test_ragged_frame_sigmas_match_the_per_item_expression(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    generator = torch.Generator().manual_seed(0)
    lengths = [3, 1, 5, 0, 2]
    vision_masks = [(torch.rand(n, 1, 1, generator=generator) > 0.5).float().to(device) for n in lengths]
    action_masks = [(torch.rand(n, 1, generator=generator) > 0.5).float().to(device) for n in lengths]
    per_item = torch.rand(len(lengths) + 2, 1, generator=generator).to(device)  # [N,1], extra rows unread
    per_frame = torch.rand(len(lengths), 6, generator=generator).to(device)  # [N,T_max] (diffusion forcing)
    cases = [
        (per_item, vision_masks, lengths),
        (per_item, action_masks, None),
        (per_frame, vision_masks, lengths),
        (per_frame, action_masks, [n if n else 1 for n in lengths]),  # one frame read where the mask is empty
        (per_item, [vision_masks[0].half(), *vision_masks[1:]], lengths),  # mixed dtypes keep the per-item form
    ]
    for sigmas, masks, frames in cases:
        actual = ragged_frame_sigmas(sigmas, masks, frames)
        expected = _per_item_sigmas(sigmas, masks, frames)
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected, strict=True):
            assert a.dtype == e.dtype and a.is_contiguous()
            torch.testing.assert_close(a, e, rtol=0, atol=0)
    assert ragged_frame_sigmas(per_item, []) == []
    # A layout the per-item expression rejects is rejected the same way.
    with pytest.raises(RuntimeError):
        _per_item_sigmas(per_frame[:, :2], vision_masks[:1], lengths[:1])
    with pytest.raises(RuntimeError):
        ragged_frame_sigmas(per_frame[:, :2], vision_masks[:1], lengths[:1])
