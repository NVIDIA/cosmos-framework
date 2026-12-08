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

"""AutoencoderKL configuration definitions.

Naming convention:
    SigLIP2_SO400M_[SingleDec|DualDec]_[L32|L48]_Video_Autoencoder
    - SingleDec: VAE-only (continuous latent)
    - DualDec: VAE + discrete decoder (for quantized latent)
    - L32/L48: latent dimension

Configs (in training order):
    - SigLIP2_SO400M_SingleDec_L32_Video_Autoencoder: L32 single decoder (S0.5 baseline)
    - SigLIP2_SO400M_SingleDec_Video_Autoencoder: L48 single decoder (Stage 1)
    - SigLIP2_SO400M_Video_Autoencoder: L48 dual decoder (Stage 2)
    - SigLIP2_SO400M_SingleDec_L32_TextDec_Autoencoder: L32 + Qwen3 text decoder (mid-training)
"""

from cosmos_framework.compatibility.diffusers.uniae import AutoencoderKL
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.model.tokenizer.visual.uniae.models.architecture import (
    get_siglip2_so400m_common_arch,
)

# =============================================================================
# Common architecture parameters (SigLIP2 SO400M backbone)
# =============================================================================

_COMMON_ARCH = get_siglip2_so400m_common_arch()


# =============================================================================
# S0.5: L32 Single Decoder (Baseline)
# =============================================================================

SigLIP2_SO400M_SingleDec_L32_Video_Autoencoder = L(AutoencoderKL)(
    **_COMMON_ARCH,
    latent_channels=32,
    quantizer_feature_dim=32,
    use_quantizer=False,
    use_dual_latent=False,
    use_text_alignment=True,
    use_post_text_alignment=True,
)


# =============================================================================
# S1: L48 Single Decoder (VAE pre-training)
# =============================================================================

SigLIP2_SO400M_SingleDec_Video_Autoencoder = L(AutoencoderKL)(
    **_COMMON_ARCH,
    latent_channels=48,
    quantizer_feature_dim=48,
    use_quantizer=False,
    use_dual_latent=False,
    use_text_alignment=True,
    use_post_text_alignment=True,
)


# =============================================================================
# S2: L48 Dual Decoder (discrete decoder training)
# =============================================================================

SigLIP2_SO400M_Video_Autoencoder = L(AutoencoderKL)(
    **_COMMON_ARCH,
    latent_channels=48,
    quantizer_feature_dim=48,
    use_quantizer=True,
    use_dual_latent=True,
    use_text_alignment=True,
    use_post_text_alignment=True,
)


# =============================================================================
# Mid-training: L48 Single Decoder + Qwen3 Text Decoder
# =============================================================================
# Encoder + continuous VAE decoder (no discrete/quantizer).
# Adds Qwen3-0.6B text decoder fed by x_no_proj through 2x2 spatial merger.
# Two-task training: image_caption (ITG loss) + image_rec (reconstruction loss).
# No ITC/ITD/post-ITD — text alignment is done via the text decoder (ITG) path.

SigLIP2_SO400M_SingleDec_L48_TextDec_Autoencoder = L(AutoencoderKL)(
    **_COMMON_ARCH,
    latent_channels=48,
    quantizer_feature_dim=48,
    use_quantizer=False,
    use_dual_latent=False,
    use_text_alignment=False,
    use_post_text_alignment=False,
    use_text_decoder=True,
    spatial_pool_size=2,
    text_decoder_model_name="Qwen/Qwen3-0.6B",
    text_decoder_gradient_checkpointing=True,
    use_checkpoint=True,
    encoder_use_checkpoint=True,
    decoder_use_checkpoint=True,
)


SigLIP2_SO400M_SingleDec_L48_TextDec_Nemotron2B_Autoencoder = L(AutoencoderKL)(
    **_COMMON_ARCH,
    latent_channels=48,
    quantizer_feature_dim=48,
    use_quantizer=False,
    use_dual_latent=False,
    use_text_alignment=False,
    use_post_text_alignment=False,
    use_text_decoder=True,
    spatial_pool_size=2,
    text_decoder_model_name="",
    text_decoder_family="nemotron_2b",
    text_decoder_gradient_checkpointing=True,
    use_checkpoint=True,
    encoder_use_checkpoint=True,
    decoder_use_checkpoint=True,
)
