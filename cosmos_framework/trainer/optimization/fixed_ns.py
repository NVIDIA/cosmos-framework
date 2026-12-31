# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Run the original quintic implementation with pointwise kernel tuning disabled."""

from collections.abc import Callable
from functools import cache

import torch

# Tuning can change the FP32 reduction tree. Only opt in previously verified
# [matrices, rows, columns] kernels, independently of the model and shard count.
QUALIFIED = frozenset(
    {
        (1, 1024, 2048),
        (1, 1152, 1152),
        (1, 1152, 4304),
        (1, 1536, 2048),
        (1, 2048, 768),
        (1, 2048, 1024),
        (1, 2048, 4096),
        (1, 2048, 4608),
        (1, 2048, 6912),
        (1, 3456, 1152),
        (1, 4096, 4608),
        (1, 4096, 13824),
        (1, 4304, 1152),
        (1, 4608, 4608),
        (1, 5120, 2048),
        (1, 13824, 2048),
        (1, 27648, 4096),
        (2, 2048, 4096),
        (2, 3072, 4096),
        (2, 4096, 1536),
        (2, 4096, 2048),
        (2, 4096, 8192),
        (2, 8192, 4096),
        (4, 512, 4096),
    }
)


@cache
def fixed() -> Callable[[torch.Tensor, int], torch.Tensor]:
    from cosmos_framework.trainer.optimization.aux_optimizer_utils import _quintic_impl

    return torch.compile(_quintic_impl, fullgraph=True, options={"triton.autotune_pointwise": False})


def orthogonalize(matrices: torch.Tensor, steps: int) -> torch.Tensor:
    single = matrices.shape[0] == 1
    result = fixed()(matrices[0] if single else matrices, steps)
    return result.unsqueeze(0) if single else result
