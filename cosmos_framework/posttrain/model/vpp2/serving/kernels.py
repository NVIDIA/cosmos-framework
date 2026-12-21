# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Keep reference GEMM shapes while batching VPP2 attention and tensor operations."""

import torch
import torch.nn.functional as functional
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.overrides import TorchFunctionMode


class RequestLinearMode(TorchFunctionMode):
    """Scope batch-invariant linear calls to one model forward, without global patches.

    BF16 GEMM kernel selection changes with the flattened batch size. Preserve
    each request's leading dimension for linear projections so another session
    cannot perturb its actions. Attention and elementwise operations stay batched.
    """

    def __init__(self, batch_size: int):
        super().__init__()
        self.batch_size = batch_size

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is functional.linear and self.batch_size > 1:
            value, *parameters = args
            if value.ndim >= 2 and value.shape[0] == self.batch_size:
                return torch.cat([func(row, *parameters, **kwargs) for row in value.split(1)])
        return func(*args, **kwargs)


def reference_attention():
    """Restore the qualified Torch SDPA choices inside this model only.

    vLLM 0.24's CUDA platform import disables cuDNN SDPA globally. The pinned
    VPP2 reference enables it; inheriting that override changes action numerics.
    The context restores the worker's previous choices after each forward.
    """
    return sdpa_kernel(
        [
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
            SDPBackend.CUDNN_ATTENTION,
        ]
    )
