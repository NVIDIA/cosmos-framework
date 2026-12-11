# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Primitive value domains of inference requests, independent of dataset code."""

from typing import Literal

CameraPoseConvention = Literal[
    "absolute", "backward_anchored", "backward_framewise", "backward_chunk_anchored_8f", "backward_chunk_anchored_16f"
]
