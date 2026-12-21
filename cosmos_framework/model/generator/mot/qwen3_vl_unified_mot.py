# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Backward-compatibility shim: this module was renamed to unified_mot.py.
# Existing serialized configs / checkpoints may reference the old module path,
# so we re-export everything from the new location.
from cosmos_framework.model.mot.unified_mot import *  # noqa: F401, F403
from cosmos_framework.model.mot.nemotron import Nemotron3DenseVLTextForCausalLM, Nemotron3DenseVLTextModel
from cosmos_framework.model.mot.qwen3_vl import Qwen3VLTextForCausalLM, Qwen3VLTextModel
from cosmos_framework.model.mot.qwen3_vl_moe import Qwen3VLMoeTextForCausalLM, Qwen3VLMoeTextModel
from cosmos_framework.model.mot.unified_mot import LayerTypes, MoTDecoderLayer, PackedAttentionMoT
from cosmos_framework.model.reasoner.nemotron.configuration_nemotron_3_dense_vl import Nemotron3DenseVLTextConfig
from cosmos_framework.model.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import Qwen3VLMoeTextConfig

Qwen3VLTextMoTDecoderLayer = MoTDecoderLayer
