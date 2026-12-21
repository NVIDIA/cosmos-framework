# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
