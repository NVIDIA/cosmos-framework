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

"""Shared CaPE tensor operations for robotics and AV, applied after mRoPE.

Domain adapters own pose conventions and token binding. These parameter-free
functions preserve the original rotate-half layout, fp32 arithmetic and casts.
On CUDA, rotary_cape runs as a Triton kernel with the same math (see
:func:`_rotary_cape_transform`).
"""

from collections.abc import Callable
from typing import Any

import torch
import triton
import triton.language as tl


def _se3_inverse(pose_se3: torch.Tensor) -> torch.Tensor:
    """Closed-form inverse of SE3 poses (..., 4, 4): [[R^T, -R^T t], [0, 1]] -- exactly rigid, no general solve."""
    rot = pose_se3[..., :3, :3]  # [...,3,3]
    trans = pose_se3[..., :3, 3]  # [...,3]
    rot_t = rot.transpose(-1, -2)  # [...,3,3]
    inv = torch.zeros_like(pose_se3)  # [...,4,4]
    inv[..., :3, :3] = rot_t  # [...,3,3]
    inv[..., :3, 3] = -torch.einsum("...ij,...j->...i", rot_t, trans)  # [...,3]
    inv[..., 3, 3] = 1.0  # [...]
    return inv  # [...,4,4]


# ----------------------------------------------------------------------------------------------------------------------
# Math (cam_uva utils/pos_emb.py; ``se3_inverse`` = cam_uva utils/pose_torch.py; fp32, one cast)
# ----------------------------------------------------------------------------------------------------------------------
def cape_payload(poses_se3: torch.Tensor) -> torch.Tensor:
    """[N, 4, 4] start poses -> [N, 32] fp32: the query matrix inv(P)^T, then the key matrix P (row-major)."""
    poses = poses_se3.float()  # [N,4,4]
    return torch.cat([_se3_inverse(poses).transpose(-1, -2).flatten(-2), poses.flatten(-2)], dim=-1)  # [N,32]


def _cape_se3_matmul(x: torch.Tensor, matrix: torch.Tensor, start_freq_idx: int) -> torch.Tensor:
    """Left-multiply every 4-channel group of the rotate-half pairs [start_freq_idx, D/2) by the token's 4x4 matrix.

    Four broadcast column terms on purpose: inductor fuses them, an einsum lowers to N tiny GEMMs.
    """
    half_dim = x.shape[-1] // 2
    slice_dim = half_dim - start_freq_idx
    if not (0 < slice_dim <= half_dim and slice_dim % 4 == 0):  # static ints: no graph break
        raise ValueError(f"CaPE needs whole 4-channel groups: head_dim={x.shape[-1]}, start_freq_idx={start_freq_idx}")
    halves = x.unflatten(-1, (2, half_dim))  # [N,H,2,D/2]
    groups = halves[..., start_freq_idx:].float().unflatten(-1, (slice_dim // 4, 4))  # [N,H,2,G,4]
    columns = matrix.float()[:, None, None, None]  # [N,1,1,1,4,4]; [..., j] is column j
    out = (
        columns[..., 0] * groups[..., 0:1]
        + columns[..., 1] * groups[..., 1:2]
        + columns[..., 2] * groups[..., 2:3]
        + columns[..., 3] * groups[..., 3:4]
    )  # [N,H,2,G,4]
    out = torch.cat([halves[..., :start_freq_idx], out.flatten(-2).to(x.dtype)], dim=-1)  # [N,H,2,D/2]
    return out.flatten(-2)  # [N,H,D]


def translation_rope_inv_freq(n_freqs: int, scale: float, theta: float, device: torch.device) -> torch.Tensor:
    """Per-axis translation frequencies ``scale * theta^(-j / n_freqs)`` in rad per metre (hero: 10, 1e3, 8 per axis)."""
    return scale / (theta ** (torch.arange(n_freqs, dtype=torch.float32, device=device) / n_freqs))  # [F]


def rotary_cape_payload(poses_se3: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """[N, 4, 4] start poses -> [N, 6 * n_freqs + 9] fp32 [cos | sin | R]; angle 3 * j + axis = t_axis * inv_freq[j]."""
    poses = poses_se3.float()  # [N,4,4]
    n_freqs = inv_freq.shape[0]
    angles = (poses[:, :3, 3, None] * inv_freq).permute(0, 2, 1).reshape(poses.shape[0], 3 * n_freqs)  # [N,3F]
    return torch.cat([angles.cos(), angles.sin(), poses[:, :3, :3].reshape(poses.shape[0], 9)], dim=-1)  # [N,P]


def _rotary_cape_transform(
    x: torch.Tensor, payload: torch.Tensor, translation_start_freq_idx: int, rotation_start_freq_idx: int
) -> torch.Tensor:
    """rotary_cape on post-RoPE q or k [N, H, D] (the same map for both): pairs [translation_start, rotation_start)
    rotate by the 3-axis translation phases in the rotate-half plane (so it commutes with mRoPE), the 3-channel groups
    of pairs [rotation_start, D/2) are left-multiplied by R (one batched matmul); fp32 math, one cast per block.

    On CUDA this runs as one Triton pass over x forward and one over the gradient backward
    (:func:`_rotary_cape_kernel`); the PyTorch math (:func:`_rotary_cape_transform_reference`) serves CPU tensors,
    dtypes the kernel does not take, and payloads that require a gradient, which the kernel does not produce.
    """
    half_dim = x.shape[-1] // 2
    n_translation_freqs = rotation_start_freq_idx - translation_start_freq_idx
    slice_dim = half_dim - rotation_start_freq_idx
    rotation_groups = 2 * slice_dim // 3
    if not (
        0 < translation_start_freq_idx < rotation_start_freq_idx
        and 0 < slice_dim
        and rotation_groups * 3 == 2 * slice_dim
    ):
        raise ValueError(
            f"invalid rotary_cape split for head_dim={x.shape[-1]}: {translation_start_freq_idx} / {rotation_start_freq_idx}"
        )
    # The kernel reads payload row ``token`` for every token of x without bounds checks, so the shapes are checked here
    # rather than left to torch.bmm as on the PyTorch path.
    if x.dim() != 3 or payload.dim() != 2 or payload.shape != (x.shape[0], 2 * n_translation_freqs + 9):
        raise ValueError(
            f"rotary_cape needs x [N, H, D] and payload [N, {2 * n_translation_freqs + 9}], "
            f"got x {tuple(x.shape)} and payload {tuple(payload.shape)}"
        )
    if (
        x.is_cuda
        and payload.device == x.device
        and x.dtype in _KERNEL_DTYPES
        and x.shape[-1] % 2 == 0
        and not payload.requires_grad
    ):
        return torch.ops.cosmos_rotary_cape.transform(x, payload, translation_start_freq_idx, rotation_start_freq_idx)
    return _rotary_cape_transform_reference(x, payload, translation_start_freq_idx, rotation_start_freq_idx)


def _rotary_cape_transform_reference(
    x: torch.Tensor, payload: torch.Tensor, translation_start_freq_idx: int, rotation_start_freq_idx: int
) -> torch.Tensor:
    """The PyTorch math of :func:`_rotary_cape_transform`, which validates the split first."""
    half_dim = x.shape[-1] // 2
    n_translation_freqs = rotation_start_freq_idx - translation_start_freq_idx
    slice_dim = half_dim - rotation_start_freq_idx
    rotation_groups = 2 * slice_dim // 3
    payload = payload.float()  # [N,P]
    translation_cos = payload[:, None, None, :n_translation_freqs]  # [N,1,1,F]
    translation_sin = payload[:, None, None, n_translation_freqs : 2 * n_translation_freqs]  # [N,1,1,F]
    # Pair (i, i + D/2) = [x1, x2] -> [x1 cos - x2 sin, x2 cos + x1 sin] = x cos + flip(x) [-sin | sin].
    rotate_half_sin = torch.cat([-translation_sin, translation_sin], dim=-2)  # [N,1,2,F]
    rotation_t = payload[:, 2 * n_translation_freqs :].unflatten(-1, (3, 3)).transpose(-1, -2)  # [N,3,3]: g R^T = R g
    halves = x.unflatten(-1, (2, half_dim))  # [N,H,2,D/2]
    translation = halves[..., translation_start_freq_idx:rotation_start_freq_idx].float()  # [N,H,2,F]
    translation = (translation * translation_cos + translation.flip(-2) * rotate_half_sin).to(x.dtype)  # [N,H,2,F]
    groups = (
        halves[..., rotation_start_freq_idx:].float().reshape(x.shape[0], x.shape[1] * rotation_groups, 3)
    )  # [N,H*G,3]
    rotated = torch.bmm(groups, rotation_t).view(x.shape[0], x.shape[1], 2, slice_dim).to(x.dtype)  # [N,H,2,S]
    return torch.cat([halves[..., :translation_start_freq_idx], translation, rotated], dim=-1).flatten(-2)  # [N,H,D]


# ----------------------------------------------------------------------------------------------------------------------
# rotary_cape as one Triton pass (CUDA). The map is orthogonal per token (identity channels, a 2-D rotation per
# translation pair, R on each 3-channel group), so its backward is the same kernel with -sin and R^T.
# ----------------------------------------------------------------------------------------------------------------------
_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_KERNEL_BLOCK_ROWS = 16  # (token, head) rows per program
# GB200 sweep (16-128 rows x 4/8 warps, bf16, 318784 tokens x 8 and 16 heads): 16 rows with 8 warps was fastest,
# 1.17x over 4 warps; larger tiles were slower.
_KERNEL_NUM_WARPS = 8


@triton.jit
def _rotary_cape_kernel(
    x_ptr: tl.tensor,
    payload_ptr: tl.tensor,
    out_ptr: tl.tensor,
    rows: int,
    heads: int,
    payload_stride: int,
    HALF: tl.constexpr,
    HALF_P2: tl.constexpr,
    T0: tl.constexpr,
    R0: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BACKWARD: tl.constexpr,
) -> None:
    """``BLOCK_R`` rows of a contiguous [N*H, 2*HALF] tensor; channel c of each half pairs with channel c of the other.

    Channels [0, T0) pass through, [T0, R0) rotate by the payload's translation phase (by its negative backward), and
    [R0, HALF) form 3-channel groups multiplied by R (R^T backward). fp32 math, one cast on store.
    """
    F: tl.constexpr = R0 - T0
    row = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)[:, None]  # [BR,1]
    col = tl.arange(0, HALF_P2)[None, :]  # [1,HP2]
    mask = (row < rows) & (col < HALF)
    base = row.to(tl.int64) * (2 * HALF)
    payload_base = (row // heads).to(tl.int64) * payload_stride
    x0 = tl.load(x_ptr + base + col, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + base + HALF + col, mask=mask, other=0.0).to(tl.float32)

    # Translation pairs: [x0, x1] -> [x0 cos - x1 sin, x1 cos + x0 sin].
    is_translation = (col >= T0) & (col < R0)
    pair = tl.where(is_translation, col - T0, 0)
    cos = tl.load(payload_ptr + payload_base + pair, mask=mask & is_translation, other=1.0)
    sin = tl.load(payload_ptr + payload_base + F + pair, mask=mask & is_translation, other=0.0)
    if BACKWARD:
        sin = -sin
    translated0 = x0 * cos - x1 * sin
    translated1 = x1 * cos + x0 * sin

    # Rotation groups: out_i = sum_m M[i, m] g_m with M = R row-major in the payload (R^T backward).
    is_rotation = col >= R0
    group_start = R0 + 3 * tl.where(is_rotation, (col - R0) // 3, 0)
    i = tl.where(is_rotation, (col - R0) % 3, 0)
    rotated0 = tl.zeros([BLOCK_R, HALF_P2], dtype=tl.float32)
    rotated1 = tl.zeros([BLOCK_R, HALF_P2], dtype=tl.float32)
    for m in tl.static_range(3):
        g0 = tl.load(x_ptr + base + group_start + m, mask=mask & is_rotation, other=0.0).to(tl.float32)
        g1 = tl.load(x_ptr + base + HALF + group_start + m, mask=mask & is_rotation, other=0.0).to(tl.float32)
        if BACKWARD:
            coeff = tl.load(payload_ptr + payload_base + 2 * F + 3 * m + i, mask=mask & is_rotation, other=0.0)
        else:
            coeff = tl.load(payload_ptr + payload_base + 2 * F + 3 * i + m, mask=mask & is_rotation, other=0.0)
        rotated0 += coeff * g0
        rotated1 += coeff * g1

    out0 = tl.where(is_rotation, rotated0, tl.where(is_translation, translated0, x0))
    out1 = tl.where(is_rotation, rotated1, tl.where(is_translation, translated1, x1))
    tl.store(out_ptr + base + col, out0.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(out_ptr + base + HALF + col, out1.to(out_ptr.dtype.element_ty), mask=mask)


def _launch_rotary_cape_kernel(
    x: torch.Tensor,
    payload: torch.Tensor,
    translation_start_freq_idx: int,
    rotation_start_freq_idx: int,
    backward: bool,
) -> torch.Tensor:
    x = x.contiguous()  # [N,H,D]
    payload = payload.float().contiguous()  # [N,P]
    out = torch.empty_like(x)  # [N,H,D]
    rows = x.shape[0] * x.shape[1]
    if rows == 0:
        return out
    half_dim = x.shape[-1] // 2
    grid = (triton.cdiv(rows, _KERNEL_BLOCK_ROWS),)
    with torch.cuda.device(x.device):
        _rotary_cape_kernel[grid](
            x,
            payload,
            out,
            rows,
            x.shape[1],
            payload.stride(0),
            HALF=half_dim,
            HALF_P2=triton.next_power_of_2(half_dim),
            T0=translation_start_freq_idx,
            R0=rotation_start_freq_idx,
            BLOCK_R=_KERNEL_BLOCK_ROWS,
            BACKWARD=backward,
            num_warps=_KERNEL_NUM_WARPS,
        )
    return out


@torch.library.custom_op("cosmos_rotary_cape::transform", mutates_args=())
def _rotary_cape_transform_op(
    x: torch.Tensor, payload: torch.Tensor, translation_start_freq_idx: int, rotation_start_freq_idx: int
) -> torch.Tensor:
    return _launch_rotary_cape_kernel(x, payload, translation_start_freq_idx, rotation_start_freq_idx, backward=False)


@_rotary_cape_transform_op.register_fake
def _(
    x: torch.Tensor, payload: torch.Tensor, translation_start_freq_idx: int, rotation_start_freq_idx: int
) -> torch.Tensor:
    return x.new_empty(x.shape)


@torch.library.custom_op("cosmos_rotary_cape::transform_backward", mutates_args=())
def _rotary_cape_transform_backward_op(
    grad: torch.Tensor, payload: torch.Tensor, translation_start_freq_idx: int, rotation_start_freq_idx: int
) -> torch.Tensor:
    return _launch_rotary_cape_kernel(grad, payload, translation_start_freq_idx, rotation_start_freq_idx, backward=True)


@_rotary_cape_transform_backward_op.register_fake
def _(
    grad: torch.Tensor, payload: torch.Tensor, translation_start_freq_idx: int, rotation_start_freq_idx: int
) -> torch.Tensor:
    return grad.new_empty(grad.shape)


def _rotary_cape_setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    _, payload, ctx.translation_start_freq_idx, ctx.rotation_start_freq_idx = inputs
    ctx.save_for_backward(payload)


def _rotary_cape_backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
    (payload,) = ctx.saved_tensors
    grad_x = _rotary_cape_transform_backward_op(
        grad, payload, ctx.translation_start_freq_idx, ctx.rotation_start_freq_idx
    )  # [N,H,D]
    return grad_x, None, None, None  # the payload is pose data: _rotary_cape_transform routes grad-requiring ones away


_rotary_cape_transform_op.register_autograd(_rotary_cape_backward, setup_context=_rotary_cape_setup_context)


PayloadFn = Callable[[torch.Tensor], torch.Tensor]  # [N,4,4] poses -> [N,P] fp32 payload
TransformFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]  # (x [N,H,D], payload [N,P]) -> [N,H,D]
