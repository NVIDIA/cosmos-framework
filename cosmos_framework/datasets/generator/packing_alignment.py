# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""True-packing alignment shared by collation and offline planning."""

import math

# The collate (datasets/reasoner/collate_fn.py) right-pads every row up to a multiple of this for FP8.
# The packer rounds its padded-cost / over_budget accounting to the SAME multiple so the two cannot
# diverge: a mismatch would silently make the budget gate and the over_budget telemetry disagree with
# the real batch shape. There is no per-run knob -- this is fixed by the FP8 kernel requirement.
FP8_PAD_MULTIPLE = 16


def round_up_to_multiple(value: int, multiple: int = FP8_PAD_MULTIPLE) -> int:
    """Round ``value`` up to a positive alignment ``multiple``."""
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}")
    return (value + multiple - 1) // multiple * multiple


def true_pack_pad_multiple(context_parallel_size: int) -> int:
    """Row alignment of a true-packed pack: FP8 alignment, and equal spans for every CP rank."""
    if context_parallel_size < 1:
        raise ValueError("context_parallel_size must be positive")
    return math.lcm(FP8_PAD_MULTIPLE, context_parallel_size)
