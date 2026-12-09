# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Hugging Face configuration for Cosmos Qwen3-VL with audio understanding."""

from typing import Any, ClassVar

from transformers import Qwen3VLMoeConfig


class CosmosQwen3VLMoeAudioConfig(Qwen3VLMoeConfig):
    """Keep the native VL configuration and its serialized cosmos_audio branch."""

    model_type: ClassVar[str] = "qwen3_vl_moe"
    cosmos_audio: dict[str, Any] | None = None
