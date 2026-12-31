# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Direct Hyperball, BF16 distributed directions, FP32 local parameter shards."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["count"])
def _dense_kernel(table, directions, lr_ptr, count, BLOCK: tl.constexpr):
    # [destination addresses | source slots], in the optimizer's original order.
    i = tl.program_id(1)
    ptr = tl.load(table + i).to(tl.pointer_type(tl.float32))
    ptr = tl.multiple_of(ptr, 16)
    slot = tl.load(table + tl.num_programs(1) + i)  # int64
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < count
    weight = tl.load(ptr + off, mask=mask, other=0.0)
    direction = tl.load(directions + slot * count + off, mask=mask, other=0.0).to(tl.float32)
    lr = tl.load(lr_ptr)
    # All selected parameters are in direct mode, wd=0 and lr ratio=1.
    # The rounded direction*lr is observable even in one optimizer step.
    decay = libdevice.sub_rn(1.0, libdevice.mul_rn(lr, 0.0))
    scaled = libdevice.mul_rn(direction, lr)
    result = libdevice.sub_rn(libdevice.mul_rn(weight, decay), scaled)
    tl.store(ptr + off, result, mask=mask)


def try_apply(
    params: list[torch.Tensor],
    back: torch.Tensor,
    indices: list[int],
    lrs: list[float | torch.Tensor],
    decays: list[float],
    ratios: list[float],
) -> str | None:
    """Return a fallback reason without mutation, or None after applying every active slot."""
    if not params or len(params) > 65535 or torch.is_grad_enabled() or torch.compiler.is_compiling():
        return "execution_mode"
    if not back.is_cuda or back.dtype != torch.bfloat16 or back.ndim != 3 or not back.is_contiguous():
        return "update_dtype_or_layout"
    if back.device.index != torch.cuda.current_device() or torch.cuda.is_current_stream_capturing():
        return "device_or_capture"
    lr = lrs[0]
    if (
        not isinstance(lr, torch.Tensor)
        or lr.ndim != 0
        or lr.dtype != torch.float32
        or lr.device != back.device
        or lr.requires_grad
        or lr.is_neg()
        or back.is_neg()
    ):
        return "lr_or_view"
    size = back.shape[1:]
    count = size.numel()
    if not count or count >= 2**31:
        return "shard_size"
    addresses = []
    for p, slot, rate, wd, ratio in zip(params, indices, lrs, decays, ratios, strict=True):
        if (
            p.dtype != torch.float32
            or p.device != back.device
            or p.shape != size
            or not p.is_contiguous()
            or p.is_neg()
        ):
            return "param_dtype_or_layout"
        if type(slot) is not int or not 0 <= slot < back.shape[0]:
            return "slot"
        if rate is not lr or type(wd) is not float or wd != 0.0 or type(ratio) is not float or ratio != 1.0:
            return "hyperparameters"
        address = p.data_ptr()
        if address % 64:
            return "alignment"
        addresses.append(address)
    # Ensure the independent shards really are disjoint. Never reorder the work table.
    ranges = [(p, 4 * count) for p in addresses]
    ranges.extend(((back.data_ptr(), back.numel() * 2), (lr.data_ptr(), 4)))
    ranges.sort()
    if any(p + width > q for (p, width), (q, _) in zip(ranges, ranges[1:])):
        return "overlap"

    # Fresh pinned storage for each batch. The non-blocking copy and the launch
    # share the current stream. PyTorch tracks pinned storage until DMA completes.
    # Keep no addresses between calls, including across checkpoint restore or offload.
    host = torch.tensor(addresses + indices, dtype=torch.int64, device="cpu", pin_memory=True)
    table = host.to(device=back.device, non_blocking=True)
    grid = (triton.cdiv(count, 1024), len(params))
    # Triton consumes launch options absent from the device signature.
    _dense_kernel[grid](
        table,
        back,
        lr,
        count,
        BLOCK=1024,
        num_warps=4,  # pyright: ignore[reportCallIssue]
        enable_fp_fusion=False,  # pyright: ignore[reportCallIssue]
        enable_reflect_ftz=False,  # pyright: ignore[reportCallIssue]
    )
    torch.autograd.graph.increment_version(params)
    return None
