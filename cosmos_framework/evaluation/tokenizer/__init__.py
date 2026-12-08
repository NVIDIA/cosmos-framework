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

"""Shared evaluation infrastructure for Cosmos3 tokenizers."""

from cosmos_framework.evaluation.tokenizer.latent_metrics import compute_video_correlation_decay_slope
from cosmos_framework.evaluation.tokenizer.model_runners import (
    KVAE_DEFAULT_PATCH_SHA256,
    KVAE_DEFAULT_REVISION,
    KVAE_DEFAULT_SOURCE_REVISION,
    KVAE_MODEL_ID,
    MINIMAX_H3_DEFAULT_REVISION,
    MINIMAX_H3_DEFAULT_VAE_SUBFOLDER,
    MINIMAX_H3_MODEL_ID,
    OFFLINE_EVAL_LOADED_STATE_SHA256_ATTRIBUTE,
    OFFLINE_EVAL_WEIGHTS_SOURCE_ATTRIBUTE,
    DCAE4x32x32EncodedBatch,
    DCAE4x32x32EvalRunner,
    DenseEvalRunner,
    KVAEEncodedBatch,
    KVAEEvalRunner,
    MiniMaxH3EncodedBatch,
    MiniMaxH3EvalRunner,
    Wan2pt2EvalRunner,
    compute_loaded_model_state_sha256,
    load_dc_ae_runner,
    load_kvae_runner,
    load_minimax_h3_runner,
    load_uniae_model,
    load_wan2pt2_runner,
)

__all__ = [
    "DCAE4x32x32EncodedBatch",
    "DCAE4x32x32EvalRunner",
    "DenseEvalRunner",
    "KVAE_DEFAULT_PATCH_SHA256",
    "KVAE_DEFAULT_REVISION",
    "KVAE_DEFAULT_SOURCE_REVISION",
    "KVAE_MODEL_ID",
    "KVAEEncodedBatch",
    "KVAEEvalRunner",
    "MINIMAX_H3_DEFAULT_REVISION",
    "MINIMAX_H3_DEFAULT_VAE_SUBFOLDER",
    "MINIMAX_H3_MODEL_ID",
    "MiniMaxH3EncodedBatch",
    "MiniMaxH3EvalRunner",
    "OFFLINE_EVAL_LOADED_STATE_SHA256_ATTRIBUTE",
    "OFFLINE_EVAL_WEIGHTS_SOURCE_ATTRIBUTE",
    "Wan2pt2EvalRunner",
    "compute_video_correlation_decay_slope",
    "compute_loaded_model_state_sha256",
    "load_dc_ae_runner",
    "load_kvae_runner",
    "load_minimax_h3_runner",
    "load_uniae_model",
    "load_wan2pt2_runner",
]
