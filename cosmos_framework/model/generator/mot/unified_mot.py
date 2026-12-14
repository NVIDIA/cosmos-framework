# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Backward-compatibility shim for serialized checkpoint configs (e.g. Cosmos3-Edge-Policy-DROID)
# and callers referencing cosmos_framework.model.generator.mot.unified_mot.
from cosmos_framework.model.mot.nemotron import Nemotron3DenseVLTextForCausalLM, Nemotron3DenseVLTextModel
from cosmos_framework.model.mot.qwen3_vl import Qwen3VLTextForCausalLM, Qwen3VLTextModel
from cosmos_framework.model.mot.qwen3_vl_moe import Qwen3VLMoeTextForCausalLM, Qwen3VLMoeTextModel
from cosmos_framework.model.mot.unified_mot import *  # noqa: F403
from cosmos_framework.model.mot.unified_mot import (
    LayerTypes,
    MoTDecoderLayer,
    Nemotron3DenseVLMoTConfig,
    PackedAttentionMoT,
    Qwen3MoTConfig,
    Qwen3VLMoeMoTConfig,
    Qwen3VLMoTConfig,
)
from cosmos_framework.model.reasoner.nemotron.configuration_nemotron_3_dense_vl import Nemotron3DenseVLTextConfig
from cosmos_framework.model.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import Qwen3VLMoeTextConfig

Qwen3VLTextMoTDecoderLayer = MoTDecoderLayer

__all__ = [
    "LayerTypes",
    "MoTDecoderLayer",
    "Nemotron3DenseVLMoTConfig",
    "Nemotron3DenseVLTextConfig",
    "Nemotron3DenseVLTextForCausalLM",
    "Nemotron3DenseVLTextModel",
    "PackedAttentionMoT",
    "Qwen3MoTConfig",
    "Qwen3VLMoTConfig",
    "Qwen3VLMoeMoTConfig",
    "Qwen3VLMoeTextConfig",
    "Qwen3VLMoeTextForCausalLM",
    "Qwen3VLMoeTextModel",
    "Qwen3VLTextConfig",
    "Qwen3VLTextForCausalLM",
    "Qwen3VLTextMoTDecoderLayer",
    "Qwen3VLTextModel",
]
