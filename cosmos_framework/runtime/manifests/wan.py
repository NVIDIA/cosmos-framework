# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Construct the canonical Wan autoencoder for explicit inference metadata."""

from typing import Any

from cosmos_framework.model.tokenizer.visual.wan_vae.wan2pt2 import WanVAE_


def build_wan_vae(**options: Any) -> WanVAE_:
    """Keep concrete tokenizer construction at the runtime assembly boundary."""
    return WanVAE_(**options)
