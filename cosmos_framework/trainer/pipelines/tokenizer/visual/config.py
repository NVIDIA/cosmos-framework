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

"""UniAE (visual tokenizer) training configuration: the ``ModelConfig`` of the split ``uniae/model.py``
``TokenizerModel`` and its EMA and latent-denoising sections (OWNERSHIP_MAP M-5.1, M-5.2; RF-024T P3 U2).

The executor has no settings of its own: the pipeline keeps ``config`` and the executor reads ``pipeline.config``
(RF-024T P2 decision D-P2-2).
"""

from __future__ import annotations

from typing import Any

import attrs

from cosmos_framework.configs.core import LazyDict
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.videomae_adversarial import (
    VideoMAEAdversarialConfig,
)

# Keep this above the production leaf-loader timeout so the initiating rank
# reports its fetch failure before peers time out in the normalizer collective.
DISTRIBUTED_NORMALIZER_PROCESS_GROUP_TIMEOUT_SECONDS = 360


@attrs.define(slots=False)
class EMAConfig:
    """Configuration for exponential moving average of model weights.

    Args:
        enabled: Whether to enable EMA tracking.
        beta: EMA decay rate (default: 0.9999).
    """

    enabled: bool = True
    beta: float = 0.9999


@attrs.define(slots=False)
class LatentDenoisingValidationConfig:
    """Configuration for deterministic fixed-resolution video latent-noise validation."""

    enabled: bool = False
    corruption_levels: tuple[float, ...] | list[float] = (0.05, 0.2)
    metric_corruption_levels: tuple[float, ...] | list[float] | None = None
    noise_seed: int = 0
    task_type: str = ""
    metric_label: str = "fullfield"
    image_height: int = 432
    image_width: int = 768
    spatial_block_size: int = 16
    tail_fraction: float = 0.01


@attrs.define(slots=False)
class LatentDenoisingTrainingConfig:
    """Configuration for DeTok-style latent-denoising tokenizer training.

    Corruption is applied only to reconstruction batches. The encoder and
    decoder remain jointly trainable, while inference continues to decode
    untouched latents through the original decoder architecture.
    """

    enabled: bool = False
    corruption_level_min: float = 0.0
    corruption_level_max: float = 0.2
    clean_sample_probability: float = 0.2
    noise_std: float = 1.0
    corruption_seed: int = 0
    latent_norm_path: str = ""
    latent_norm_backend_args: dict[str, Any] = attrs.Factory(dict)
    expected_sidecar_sha256: str = ""
    expected_checkpoint_path: str = ""
    require_checkpoint_identity: bool = False
    validation: LatentDenoisingValidationConfig = attrs.Factory(LatentDenoisingValidationConfig)


@attrs.define(slots=False)
class ModelConfig:
    """Configuration for TokenizerModel.

    Args:
        network: LazyDict config for the tokenizer network.
        loss: LazyDict config for the loss module.
        metric: LazyDict config for the metric module.
        ema: EMA configuration.
        precision: Model precision ("bfloat16", "float16", "float32").
        eval_fid: Whether to compute FID during evaluation.
        eval_lpips: Whether to compute online LPIPS for image and TokenBench
            video reconstruction validation.
        eval_imagenet_zeroshot: Whether to compute ImageNet zero-shot accuracy.
        eval_coco_retrieval: Whether to compute COCO image-text retrieval metrics.
        max_grad_norm: Maximum gradient norm for clipping (default: 1.0).
            Set to None to disable gradient clipping.
        keys_not_to_resume: List of model parameter keys to skip when loading checkpoint.
            Supports exact match ("network.proj.weight") or wildcard ("network.decoder.*.weight").
            Skipped keys will be randomly initialized.
        freeze_continuous_path: Whether to freeze the continuous VAE path (encoder, proj, decoder).
            Used for Stage 2 training where only discrete_decoder and trainable quantizer
            parameters are trained; residual-VQ codebooks remain EMA-updated.
        decoder_only_finetune: Whether to freeze every tokenizer-network parameter
            except the continuous reconstruction decoder. This is distinct from
            Stage 2's discrete-path freeze contract.
        temporal_batch_size_sampling_seed: Optional seed for selecting the same
            temporal encoder/decoder chunk sizes on every distributed rank for
            a given training iteration and task. None keeps rank-local sampling.
        text_decoder_logit_chunk_size: Optional number of decoder positions to
            project to vocabulary logits at once during tokenizer-native VQA
            validation. None retains the dense validation path.
        reconstruction_latent_mode: Posterior statistic used as the clean
            reconstruction latent during training. ``sample`` preserves VAE
            gradients through both mean and log-variance; ``mean`` provides a
            deterministic latent and no reconstruction gradient to log-variance.
        latent_denoising: DeTok-style latent corruption settings for
            reconstruction training.
        distributed_normalizer_process_group_timeout_seconds: Maximum Gloo
            wait for prefetched distributed loss normalizers.
    """

    network: LazyDict | None = None
    loss: LazyDict | None = None
    metric: LazyDict | None = None
    ema: EMAConfig = attrs.Factory(EMAConfig)
    precision: str = "bfloat16"
    eval_fid: bool = True
    eval_lpips: bool = False
    eval_imagenet_zeroshot: bool = True
    eval_coco_retrieval: bool = False
    max_grad_norm: float | None = 1.0
    keys_not_to_resume: list[str] = attrs.Factory(list)
    freeze_continuous_path: bool = False
    unfreeze_continuous_decoder: bool = False
    decoder_only_finetune: bool = False
    temporal_batch_size_sampling_seed: int | None = None
    text_decoder_logit_chunk_size: int | None = None
    reconstruction_latent_mode: str = "sample"
    latent_denoising: LatentDenoisingTrainingConfig = attrs.Factory(LatentDenoisingTrainingConfig)
    video_adversarial: VideoMAEAdversarialConfig = attrs.Factory(VideoMAEAdversarialConfig)
    distributed_normalizer_process_group_timeout_seconds: int = DISTRIBUTED_NORMALIZER_PROCESS_GROUP_TIMEOUT_SECONDS
