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

"""Loss configuration definitions.

Configs (in training order):
    - SigLIP2_SO400M_SingleDec_Loss: Single decoder loss (S0.5, S1)
    - SigLIP2_SO400M_DualDec_S2_Loss: Dual decoder S2 loss (frozen continuous path)
    - SigLIP2_SO400M_Loss: Dual decoder joint training (future use)
"""

from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses import LPIPSWithDiscriminator

# =============================================================================
# Common loss parameters
# =============================================================================

_COMMON_LOSS = dict(
    pixel_weight=1.0,
    perceptual_weight=10.0,
    # Historical recipes keep LPIPS and Gram on the paired 256 crop.
    # Native-bucket experiments opt in explicitly and carry bounded budgets.
    perceptual_spatial_mode="shared_crop",
    perceptual_max_pixels_per_forward=None,
    perceptual_channels_last=False,
    perceptual_cudnn_benchmark=None,
    perceptual_validate_nonnegative_once=False,
    clip_weight=1.0,
    gram_weight=1000.0,
    gram_spatial_mode="shared_crop",
    gen_weight=0.1,
    itc_weight=0.0,
    use_itc_loss=False,
    use_disc_loss=False,
    normalize_loss=True,
    itc_loss_type="SiglipLoss",
    outlier_loss_weight=0.0,
    outlier_loss_threshold=3.0,
    outlier_loss_log_only=False,
    lcr_loss_weight=0.0,
    lcr_loss_threshold=0.75,
    lcr_loss_log_only=False,
    lcr_loss_temporal_layout="first_frame_spatial",
    lcr_loss_temporal_tail_mode="overlap",
    lcr_loss_adaptive_weight=False,
    lcr_loss_adaptive_multiplier=0.1,
    lcr_loss_adaptive_max=1.0e8,
    video_perceptual_max_total_pixels=None,
)


# =============================================================================
# S0.5 & S1: Single Decoder Loss (VAE training)
# =============================================================================

SigLIP2_SO400M_SingleDec_Loss = L(LPIPSWithDiscriminator)(
    **_COMMON_LOSS,
    kl_weight=1.0e-8,
    itd_weight=1.0,
    post_itd_weight=0.05,
    use_itd_loss=True,
    use_post_itd_loss=True,
    use_rec_loss=True,
    use_reg_loss=True,
    disentangle_itc_rec=True,
    itd_temperature=2.0,
    # No discrete path
    discrete_weight=0.0,
    use_dual_latent=False,
    discrete_rec_weight=0.0,
)


# =============================================================================
# S2: Dual Decoder Loss (frozen continuous path, train discrete only)
# =============================================================================

SigLIP2_SO400M_DualDec_S2_Loss = L(LPIPSWithDiscriminator)(
    **_COMMON_LOSS,
    kl_weight=0.0,  # No KL - continuous path frozen
    itd_weight=0.0,  # No ITD - encoder frozen
    post_itd_weight=0.0,
    use_itd_loss=False,
    use_post_itd_loss=False,
    use_rec_loss=True,
    use_reg_loss=False,
    disentangle_itc_rec=False,
    itd_temperature=1.0,
    # Discrete path only
    discrete_weight=0.25,
    use_dual_latent=False,
    discrete_rec_weight=1.0,
)


# =============================================================================
# S2 variant: Dual Decoder Loss with unfrozen continuous decoder
# Encoder frozen, continuous decoder gets low LR, discrete decoder gets full LR.
# Both paths contribute to loss equally; LR multiplier controls update magnitude.
# =============================================================================

SigLIP2_SO400M_DualDec_S2_UnfreezeVAEDec_Loss = L(LPIPSWithDiscriminator)(
    **_COMMON_LOSS,
    kl_weight=0.0,  # No KL - encoder frozen, latent distribution won't change
    itd_weight=0.0,  # No ITD - encoder frozen
    post_itd_weight=0.0,
    use_itd_loss=False,
    use_post_itd_loss=False,
    use_rec_loss=True,
    use_reg_loss=False,
    disentangle_itc_rec=False,
    itd_temperature=1.0,
    # Both paths contribute to loss
    discrete_weight=0.25,
    use_dual_latent=True,
    discrete_rec_weight=1.0,  # Equal loss weight; LR controls update magnitude
)


# =============================================================================
# S2 variant: Single decoder with frozen encoder/proj and trainable continuous decoder
# Used for decoder-only adaptation experiments such as temporal-causal finetuning.
# =============================================================================

SigLIP2_SO400M_SingleDec_S2_DecoderTune_Loss = L(LPIPSWithDiscriminator)(
    **_COMMON_LOSS,
    kl_weight=0.0,  # Encoder/proj are frozen, latent distribution is treated as fixed
    itd_weight=0.0,  # No text/image alignment while encoder is frozen
    post_itd_weight=0.0,
    use_itd_loss=False,
    use_post_itd_loss=False,
    use_rec_loss=True,
    use_reg_loss=False,
    disentangle_itc_rec=False,
    itd_temperature=1.0,
    # No discrete path
    discrete_weight=0.0,
    use_dual_latent=False,
    discrete_rec_weight=0.0,
)


# =============================================================================
# S3: Dual Decoder Joint Training (train both paths together)
# =============================================================================

SigLIP2_SO400M_Loss = L(LPIPSWithDiscriminator)(
    **_COMMON_LOSS,
    kl_weight=1.0e-8,
    itd_weight=1.0,
    post_itd_weight=0.05,
    use_itd_loss=True,
    use_post_itd_loss=True,
    use_rec_loss=True,
    use_reg_loss=True,
    disentangle_itc_rec=True,
    itd_temperature=1.0,
    # Both paths
    discrete_weight=0.25,
    use_dual_latent=True,
    discrete_rec_weight=0.25,
)


# =============================================================================
# Mid-training: Single Decoder + Text Decoder (ITG) Loss
# =============================================================================
# For caption tasks: ITG loss only (disentangle_itc_rec skips reconstruction).
# For image_rec: reconstruction + perceptual + KL (same as S0.5/S1).
# For video_rec: reconstruction + framewise LPIPS + KL.
# No ITC/ITD — text understanding via the configured causal-LM text decoder.

SigLIP2_SO400M_SingleDec_TextDec_Loss = L(LPIPSWithDiscriminator)(
    **_COMMON_LOSS,
    kl_weight=1.0e-8,
    # No contrastive/distillation — text decoder handles text alignment
    itd_weight=0.0,
    post_itd_weight=0.0,
    use_itd_loss=False,
    use_post_itd_loss=False,
    # Reconstruction + KL for image_rec tasks
    use_rec_loss=True,
    use_reg_loss=True,
    # Video reconstruction uses all-frame LPIPS without CLIP/Gram.
    video_perceptual_weight=4.0,
    video_rec_weight=1.0,
    video_perceptual_chunk_frames=32,
    video_perceptual_sampling="stratified",
    video_perceptual_jitter=True,
    # Optional AToken-style I3D video Gram/feature loss for video_rec.
    video_gram_weight=0.0,
    video_feature_weight=0.0,
    video_i3d_checkpoint_path="s3://bucket/pretrain_model/video_gpt.pt",
    video_i3d_crop_num_frames=16,
    video_i3d_crop_size=224,
    video_i3d_feature_layers=[0, 1],
    # Caption tasks skip reconstruction (only ITG loss)
    disentangle_itc_rec=True,
    itd_temperature=1.0,
    # No discrete path
    discrete_weight=0.0,
    use_dual_latent=False,
    discrete_rec_weight=0.0,
    # Image-to-text generation loss (configured causal-LM text decoder)
    itg_weight=1.0,
    use_itg_loss=True,
    itg_loss_chunk_size=None,
)
