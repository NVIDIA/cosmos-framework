# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Transformers compatibility shared by the public training and inference entry points."""

from cosmos_framework.model.generator.qwen3_vl_compat import apply_qwen3_vl_patch_embed_compat

__all__ = ["apply_qwen3_vl_patch_embed_compat"]
