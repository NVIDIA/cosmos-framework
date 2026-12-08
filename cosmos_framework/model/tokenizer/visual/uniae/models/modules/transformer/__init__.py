# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Transformer blocks for sparse tokenizers.

This module provides transformer block implementations:
    - blocks: SparseTransformerBlock, SparseFeedForwardNet, AbsolutePositionEmbedder
    - modulated: ModulatedSparseTransformerBlock with adaptive layer norm conditioning
"""

from cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.blocks import (
    SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER,
    SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY,
    SPARSE_TRANSFORMER_CHECKPOINT_SCOPES,
    AbsolutePositionEmbedder,
    LearnedPositionEmbedder,
    LearnedPositionEmbedder4D,
    SparseFeedForwardNet,
    SparseMultiheadAttentionPoolingHead,
    SparseTransformerBlock,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.transformer.modulated import (
    ModulatedSparseTransformerBlock,
    ModulatedSparseTransformerCrossBlock,
)

__all__ = [
    "AbsolutePositionEmbedder",
    "LearnedPositionEmbedder",
    "LearnedPositionEmbedder4D",
    "SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_FULL_LAYER",
    "SPARSE_TRANSFORMER_CHECKPOINT_SCOPE_MLP_ONLY",
    "SPARSE_TRANSFORMER_CHECKPOINT_SCOPES",
    "SparseFeedForwardNet",
    "SparseMultiheadAttentionPoolingHead",
    "SparseTransformerBlock",
    "ModulatedSparseTransformerBlock",
    "ModulatedSparseTransformerCrossBlock",
]
