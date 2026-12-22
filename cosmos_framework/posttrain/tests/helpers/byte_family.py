# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The Qwen3.6 family over a byte-level template stand-in's end boundary (test fixture)."""

from __future__ import annotations

from cosmos_framework.posttrain.roles.rollout.serving.families import EndBoundary, Qwen36


class QwenBytes(Qwen36):
    """Production ``Qwen36`` continuation rules (dummy conversation, appendable roles, consistent kwargs) with the
    turn end given in the stand-in template's token ids rather than read from a tokenizer."""

    def __init__(self, end: tuple[int, ...]) -> None:
        self.boundary = EndBoundary(end)
