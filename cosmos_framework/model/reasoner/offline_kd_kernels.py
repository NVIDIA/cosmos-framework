# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Forward-only row normalizers for the offline KD bucket tail, as Megatron-LM's ``topk_kl_div`` (logits - max in
FP32, then ``log(sum(exp))``), in one pass over the logits tile on GPU (online max and rescaled sum, as Liger's CE)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_SIZE = 32768  # Liger's CE block (MAX_FUSED_SIZE) and warps
_NUM_WARPS = 32


@triton.jit
def _row_log_normalizers_kernel(
    X_ptr,
    X_stride,
    m_ptr,
    log_d_ptr,
    log_dt_ptr,
    n_cols,
    inv_t,
    TEMPERED: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    X_ptr += row * X_stride
    m = float("-inf")
    d = 0.0
    dt = 0.0
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        x = tl.load(X_ptr + offsets, mask=offsets < n_cols, other=float("-inf")).cast(tl.float32)
        m_new = tl.maximum(m, tl.max(x))
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new))
        if TEMPERED:
            dt = dt * tl.exp((m - m_new) * inv_t) + tl.sum(tl.exp((x - m_new) * inv_t))
        m = m_new
    tl.store(m_ptr + row, m)
    tl.store(log_d_ptr + row, tl.log(d))
    if TEMPERED:
        tl.store(log_dt_ptr + row, tl.log(dt))


def row_log_normalizers(logits: torch.Tensor, temperature: float) -> tuple[torch.Tensor, ...]:
    """Per row of CUDA ``logits`` [rows, V]: ``m = max(z)``, ``log_d = log(sum(exp(z - m)))`` and ``log_dt =
    log(sum(exp((z - m) / T)))`` (``log_d`` itself at T 1), all FP32 with FP32 accumulation."""
    assert logits.stride(-1) == 1, "row_log_normalizers needs unit column stride"
    rows, vocabulary = logits.shape
    m, log_d = (torch.empty(rows, dtype=torch.float32, device=logits.device) for _ in range(2))
    tempered = temperature != 1.0
    log_dt = torch.empty_like(log_d) if tempered else log_d
    _row_log_normalizers_kernel[(rows,)](
        logits,
        logits.stride(0),
        m,
        log_d,
        log_dt,
        vocabulary,
        1.0 / temperature,
        TEMPERED=tempered,
        BLOCK_SIZE=min(_BLOCK_SIZE, triton.next_power_of_2(vocabulary)),
        num_warps=_NUM_WARPS,
    )
    return m, log_d, log_dt
