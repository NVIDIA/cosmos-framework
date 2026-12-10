# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""
the internal repository Attention Subpackage:
Unified implementation for all Attention implementations.

SDPA Backend: dense attention through ``torch.nn.functional.scaled_dot_product_attention``.
"""

from cosmos_framework.model.attention.sdpa.functions import sdpa_attention

__all__ = ["sdpa_attention"]
