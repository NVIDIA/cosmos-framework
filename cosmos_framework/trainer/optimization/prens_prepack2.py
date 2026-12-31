# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Local FP32 momentum update and BF16 packing for continuous FSDP2 reduce-scatter views."""

from collections import Counter

import torch
import triton
import triton.language as tl

from cosmos_framework.trainer.optimization.packed_shapes import DenseLayout


@triton.jit
def _pre_ns(
    table,
    out,
    elements,
    coefficient,
    NESTEROV: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < elements
    packed = out + slot * elements + i
    addr = tl.load(table + slot * 2)
    if addr != 0:
        grad = addr.to(tl.pointer_type(tl.float32))
        mom = tl.load(table + slot * 2 + 1).to(tl.pointer_type(tl.float32))
        # Both pointers have a 4-byte guarantee. No wider alignment is assumed for any slot.
        g = tl.load(grad + i, valid, 0.0)
        b = tl.load(mom + i, valid, 0.0)
        b = tl.fma(b, coefficient, g)
        tl.store(mom + i, b, valid)
        x = tl.fma(b, coefficient, g) if NESTEROV else b
        tl.store(packed, x.to(tl.bfloat16, fp_downcast_rounding="rtne"), valid)
    else:
        tl.store(packed, 0.0, valid)


def inspect_batch(
    grads: list[torch.Tensor],
    buffers: list[torch.Tensor],
    indices: list[int],
    shard: torch.Tensor,
    actual: int,
    capacity: int,
    momentum: float,
    nesterov: bool,
    dtype: torch.dtype,
    *,
    layout: DenseLayout | None = None,
) -> tuple[dict[str, object], list[int] | None]:
    """Return exact pre-launch layout evidence and the checked address table. No pointer values are logged."""
    report: dict[str, object] = dict(
        size=actual,
        capacity=capacity,
        indices=list(indices),
        shape=list(shard.shape),
        coefficient=momentum,
        nesterov=nesterov,
        output=str(dtype),
        path="original",
        grad_mod16={},
        buffer_mod16={},
        grad_word_offsets={},
        buffer_word_offsets={},
        fallback=None,
        bad_slot=None,
    )

    def reject(reason: str, slot: int | None = None) -> tuple[dict[str, object], None]:
        report.update(fallback=reason, bad_slot=slot)
        return report, None

    if torch.is_grad_enabled():
        return reject("grad_enabled")
    if type(momentum) is not float or momentum != 0.95 or type(nesterov) is not bool or dtype != torch.bfloat16:
        return reject("hyperparameters")
    if not shard.is_cuda or shard.dtype != torch.float32:
        return reject("shard_device_or_dtype")
    if (
        shard.layout != torch.strided
        or not shard.is_contiguous()
        or shard.is_conj()
        or shard.is_neg()
        or shard.ndim != 2
        or layout is None
        or not layout.matches(tuple(shard.shape), capacity, actual)
    ):
        return reject("shard_layout")
    if (
        type(actual) is not int
        or type(capacity) is not int
        or capacity > 65535  # Triton grid Y limit
        or capacity * shard.numel() >= 2**31
    ):
        return reject("capacity")
    if (
        len(grads) != len(buffers)
        or len(grads) != len(indices)
        or len(set(indices)) != len(indices)
        or any(type(i) is not int or i < 0 or i >= actual for i in indices)
    ):
        return reject("active_slots")
    table = [0] * (2 * capacity)
    spans = [(shard.data_ptr(), shard.data_ptr() + 4 * shard.numel(), "shard", -1)]
    for j, (role, tensors) in enumerate((("grad", grads), ("buffer", buffers))):
        mod, offsets = Counter(), Counter()
        for slot, x in zip(indices, tensors, strict=True):
            if type(x) is not torch.Tensor:
                return reject(role + "_type", slot)
            if x.device != shard.device:
                return reject(role + "_device", slot)
            if x.dtype != torch.float32:
                return reject(role + "_dtype", slot)
            if x.shape != shard.shape:
                return reject(role + "_shape", slot)
            if x.layout != torch.strided or not x.is_contiguous():
                return reject(role + "_stride", slot)
            if x.is_neg() or x.is_conj():
                return reject(role + "_negative_or_conjugate", slot)
            ptr, offset = x.data_ptr(), x.storage_offset()
            if not ptr or ptr % 4:
                return reject(role + "_not_word_aligned", slot)
            if offset < 0 or (offset + x.numel()) * 4 > x.untyped_storage().nbytes():
                return reject(role + "_storage_bounds", slot)
            mod[str(ptr % 16)] += 1
            offsets[str(offset)] += 1
            spans.append((ptr, ptr + x.numel() * 4, role, slot))
            table[slot * 2 + j] = ptr
        report[role + "_mod16"] = dict(mod)
        report[role + "_word_offsets"] = dict(offsets)
    spans.sort()
    for a, b in zip(spans, spans[1:]):
        if a[1] > b[0]:
            return reject(a[2] + "_" + b[2] + "_overlap", b[3])
    report["path"] = "aligned16" if all(addr % 16 == 0 for addr in table) else "word4"
    return report, table


def execute(
    inputs: tuple[list[torch.Tensor], list[torch.Tensor], list[int], torch.Tensor, int, int, float, bool, torch.dtype],
    *,
    layout: DenseLayout | None = None,
    dispatch: dict[str, int] | None = None,
) -> torch.Tensor | None:
    """Build and consume the table in one call so no unvalidated pointers cross the call boundary."""
    report, table = inspect_batch(*inputs, layout=layout)
    if dispatch is not None:
        key = "pre" if table is not None else f"pre.{report['fallback']}.{report['shape']}"
        dispatch[key] = dispatch.get(key, 0) + 1
    if table is None:
        return None
    grads, buffers, indices, shard, actual, capacity, momentum, nesterov, dtype = inputs
    with torch.cuda.device(shard.device):
        addresses = torch.tensor(table, device="cpu", dtype=torch.int64, pin_memory=True).to(
            shard.device, non_blocking=True
        )
        out = shard.new_empty((capacity, *shard.shape), dtype=dtype)
        count = shard.numel()
        # Triton consumes launch options absent from the device signature.
        _pre_ns[(triton.cdiv(count, 1024), capacity)](
            addresses,
            out,
            count,
            momentum,
            nesterov,
            1024,
            num_warps=4,  # pyright: ignore[reportCallIssue]
            enable_fp_fusion=False,  # pyright: ignore[reportCallIssue]
        )
        if buffers:
            torch.autograd.graph.increment_version(buffers)
    return out
