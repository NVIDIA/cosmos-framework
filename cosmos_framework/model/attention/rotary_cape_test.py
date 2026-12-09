# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------

from unittest import mock

import pytest
import torch

from cosmos_framework.model.attention import rotary_cape
from cosmos_framework.model.attention.rotary_cape import (
    _rotary_cape_transform,
    _rotary_cape_transform_reference,
    rotary_cape_payload,
    translation_rope_inv_freq,
)

TRANSLATION, ROTATION, HEAD_DIM = 31, 55, 128  # the hero rotary_cape split


def _payload(tokens: int, device: torch.device, requires_grad: bool = False) -> torch.Tensor:  # returns [N,P]
    generator = torch.Generator(device="cpu").manual_seed(tokens)
    rotations, _ = torch.linalg.qr(torch.randn(tokens, 3, 3, generator=generator, dtype=torch.float64))  # [N,3,3]
    poses = torch.eye(4, dtype=torch.float64).repeat(tokens, 1, 1)  # [N,4,4]
    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = torch.randn(tokens, 3, generator=generator, dtype=torch.float64) * 20
    inv_freq = translation_rope_inv_freq((ROTATION - TRANSLATION) // 3, 10.0, 1000.0, device)  # [F]
    return rotary_cape_payload(poses.float().to(device), inv_freq).requires_grad_(requires_grad)


def _forward_backward(
    transform, x: torch.Tensor, payload: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.detach().requires_grad_(True)
    out = transform(x, payload, TRANSLATION, ROTATION)  # [N,H,D]
    out.backward(grad)
    return out.detach(), x.grad


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="The rotary_cape kernel is CUDA-only.")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens,heads", [(1, 1), (37, 3), (1000, 8)])
def test_kernel_matches_the_pytorch_math_forward_and_backward(dtype: torch.dtype, tokens: int, heads: int) -> None:
    device = torch.device("cuda")
    x = torch.randn(tokens, heads, HEAD_DIM, device=device, dtype=dtype)  # [N,H,D]
    grad = torch.randn_like(x)  # [N,H,D]
    payload = _payload(tokens, device)
    out, dx = _forward_backward(_rotary_cape_transform, x, payload, grad)
    # The reference in fp64 bounds both implementations; each rounds its fp32 result to ``dtype`` once.
    ref, ref_dx = _forward_backward(_rotary_cape_transform_reference, x.double(), payload.double(), grad.double())
    tolerance = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out.double(), ref, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(dx.double(), ref_dx, rtol=tolerance, atol=tolerance)
    assert out.dtype == dtype and dx.dtype == dtype


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="The rotary_cape kernel is CUDA-only.")
def test_kernel_under_compile_with_a_dynamic_token_count() -> None:
    device = torch.device("cuda")
    torch._dynamo.reset()
    # As the camera-pose dispatch installs it: the split points are closure constants.
    compiled = torch.compile(
        lambda x, payload: _rotary_cape_transform(x, payload, TRANSLATION, ROTATION), fullgraph=True
    )
    for tokens in (257, 1031):
        x = torch.randn(tokens, 4, HEAD_DIM, device=device, dtype=torch.bfloat16)  # [N,H,D]
        torch._dynamo.maybe_mark_dynamic(x, 0)
        grad = torch.randn_like(x)  # [N,H,D]
        payload = _payload(tokens, device)
        torch._dynamo.maybe_mark_dynamic(payload, 0)
        out, dx = _forward_backward(lambda x_, p_, _t, _r: compiled(x_, p_), x, payload, grad)
        ref, ref_dx = _forward_backward(_rotary_cape_transform, x, payload, grad)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        torch.testing.assert_close(dx, ref_dx, rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.CPU
def test_cpu_tensors_take_the_pytorch_math() -> None:
    x = torch.randn(5, 2, HEAD_DIM)  # [N,H,D]
    payload = _payload(5, torch.device("cpu"))
    with mock.patch.object(rotary_cape, "_launch_rotary_cape_kernel", side_effect=AssertionError("kernel on CPU")):
        out = _rotary_cape_transform(x, payload, TRANSLATION, ROTATION)  # [N,H,D]
    torch.testing.assert_close(out, _rotary_cape_transform_reference(x, payload, TRANSLATION, ROTATION))


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs a CUDA tensor to reach the dispatch decision.")
def test_a_payload_that_requires_grad_takes_the_pytorch_math() -> None:
    device = torch.device("cuda")
    x = torch.randn(6, 2, HEAD_DIM, device=device, requires_grad=True)  # [N,H,D]
    payload = _payload(6, device, requires_grad=True)
    with mock.patch.object(rotary_cape, "_launch_rotary_cape_kernel", side_effect=AssertionError("kernel drops dP")):
        out = _rotary_cape_transform(x, payload, TRANSLATION, ROTATION)  # [N,H,D]
    out.sum().backward()
    assert payload.grad is not None and x.grad is not None


@pytest.mark.L0
@pytest.mark.CPU
def test_invalid_splits_are_still_rejected_before_dispatch() -> None:
    x = torch.randn(2, 1, HEAD_DIM)  # [N,H,D]
    with pytest.raises(ValueError, match="invalid rotary_cape split"):
        _rotary_cape_transform(x, torch.zeros(2, 57), 31, 56)
    with pytest.raises(ValueError, match="needs x"):
        _rotary_cape_transform(x, torch.zeros(2, 10), TRANSLATION, ROTATION)
    # A payload row per token: the CUDA kernel would otherwise read past a short payload.
    with pytest.raises(ValueError, match="needs x"):
        _rotary_cape_transform(x, _payload(1, torch.device("cpu")), TRANSLATION, ROTATION)
