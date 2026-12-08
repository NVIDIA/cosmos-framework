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

"""Combined loss function for tokenizer training.

Implements LPIPSWithDiscriminator which combines multiple loss components:
- Pixel/L1 reconstruction loss
- LPIPS perceptual loss (VGG16-based)
- CLIP perceptual loss
- Gram matrix style loss
- I3D video Gram/feature loss
- KL divergence regularization
- Local Correlation Regularization (LCR)
- Latent outlier penalty
- Image-text distillation loss
- Commitment loss (for quantizers)
"""

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint_utils

from cosmos_framework.data.tokenizer.visual.task_types import TaskFamily, task_type_is
from cosmos_framework.model.tokenizer.visual.uniae.tensor_ops import (
    cat_with_bounded_inputs,
    stack_with_bounded_inputs,
)
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.image_text_loss import (
    ClipLoss,
    SiglipDistilLoss,
    SigLipLoss,
)
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.clip import (
    load_clip_vision_model_with_activations,
)
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.gram import GramMatrixLoss
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.lpips import LPIPS
from cosmos_framework.trainer.pipelines.tokenizer.visual.losses.perceptuals.video_i3d import (
    I3DVideoFeatureLoss,
)

OUTLIER_LOSS_NORM_EPS = 1e-12
LCR_CHANNEL_STD_EPS = 1e-6
LCR_VECTOR_NORM_EPS = 1e-8
SPATIAL_LOSS_MODES: frozenset[str] = frozenset({"shared_crop", "native_bucket"})


@dataclass
class PrefetchedDistributedNormalizer:
    """Asynchronously reduced normalization values consumed when loss needs them."""

    local_values_cpu: torch.Tensor  # [K] | []
    target_device: torch.device
    global_values_cpu: torch.Tensor | None = None  # [K] | [] | None
    global_values_device: torch.Tensor | None = None  # [K] | [] | None
    work: Any | None = None

    def wait(self) -> torch.Tensor:
        """Finish the reduction and materialize the small result on its target device."""
        if self.work is not None:
            self.work.wait()
            self.work = None
        if self.global_values_device is None:
            if self.global_values_cpu is None:
                raise RuntimeError("Prefetched normalizer has neither CPU nor device reduction values.")
            self.global_values_device = self.global_values_cpu.to(device=self.target_device)  # [K] | []
        return self.global_values_device


@dataclass
class LocalCorrelationWindowParts:
    """Sufficient statistics for one family of complete LCR windows."""

    correlation_sum: torch.Tensor  # []
    window_count: torch.Tensor  # []


class LPIPSWithDiscriminator(nn.Module):
    """Combined loss for tokenizer training.

    Supports multiple loss components including reconstruction losses,
    perceptual losses, regularization, and image-text alignment.
    """

    def __init__(
        self,
        kl_weight: float = 0.000001,
        pixel_weight: float = 1.0,
        perceptual_weight: float = 1.0,
        perceptual_spatial_mode: str = "shared_crop",
        perceptual_max_pixels_per_forward: int | None = None,
        perceptual_channels_last: bool = False,
        perceptual_cudnn_benchmark: bool | None = None,
        perceptual_validate_nonnegative_once: bool = False,
        video_perceptual_weight: float = 0.0,
        video_rec_weight: float = 1.0,
        video_perceptual_min_frames: int | None = None,
        video_perceptual_max_frames: int | None = None,
        video_perceptual_target_stride_frames: int | None = None,
        video_perceptual_chunk_frames: int | None = None,
        video_perceptual_max_total_pixels: int | None = None,
        video_perceptual_sampling: str = "stratified",
        video_perceptual_jitter: bool = True,
        video_gram_weight: float = 0.0,
        video_feature_weight: float = 0.0,
        video_i3d_checkpoint_path: str | None = "s3://bucket/pretrain_model/video_gpt.pt",
        video_i3d_crop_num_frames: int = 16,
        video_i3d_crop_size: int = 224,
        video_i3d_feature_layers: list[int] | None = None,
        clip_weight: float = 1.0,
        gram_weight: float = 0.0,
        gram_spatial_mode: str = "shared_crop",
        itc_weight: float = 0.0,
        itd_weight: float = 0.0,
        post_itd_weight: float = 0.0,
        gen_weight: float = 1.0,
        use_itc_loss: bool = False,
        use_itd_loss: bool = False,
        use_post_itd_loss: bool = False,
        use_disc_loss: bool = False,
        use_rec_loss: bool = True,
        use_reg_loss: bool = True,
        normalize_loss: bool = False,
        disentangle_itc_rec: bool = False,
        itc_loss_type: str = "SiglipLoss",
        itd_temperature: float = 1.0,
        discrete_weight: float = 0.25,
        use_dual_latent: bool = False,
        discrete_rec_weight: float = 0.5,
        itg_weight: float = 0.0,
        use_itg_loss: bool = False,
        itg_loss_chunk_size: int | None = None,
        use_itg_weighted_ce: bool = False,
        itg_weighted_ce_exponent: float = 0.5,
        outlier_loss_weight: float = 0.0,
        outlier_loss_threshold: float = 3.0,
        outlier_loss_log_only: bool = False,
        lcr_loss_weight: float = 0.0,
        lcr_loss_threshold: float = 0.75,
        lcr_loss_log_only: bool = False,
        lcr_loss_temporal_layout: str = "first_frame_spatial",
        lcr_loss_temporal_tail_mode: str = "overlap",
        lcr_loss_adaptive_weight: bool = False,
        lcr_loss_adaptive_multiplier: float = 0.1,
        lcr_loss_adaptive_max: float = 1.0e8,
        globally_reduce_loss_metrics: bool = True,
        pack_itg_normalization_reductions: bool = False,
        pack_reconstruction_normalization_reductions: bool = False,
        prefetch_distributed_normalizers_with_gloo: bool = False,
        prefetch_distributed_normalizers_with_nccl: bool = False,
        prefetch_distributed_normalizers_across_accumulation: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize LPIPSWithDiscriminator.

        Args:
            kl_weight: Weight for KL divergence loss.
            pixel_weight: Weight for pixel/L1 reconstruction loss.
            perceptual_weight: Weight for LPIPS perceptual loss.
            perceptual_spatial_mode: Spatial view used only by image and video
                LPIPS. ``"shared_crop"`` preserves the historical paired crop;
                ``"native_bucket"`` uses the reconstruction bucket resolution.
                CLIP remains on the shared crop.
            perceptual_max_pixels_per_forward: Optional soft pixel budget for
                each native-resolution VGG invocation. Frames with the same
                shape are grouped up to this budget; one frame is always allowed.
            perceptual_channels_last: Whether the frozen LPIPS and Gram modules
                and their 4-D input chunks should use channels-last memory
                format. Disabled by default for historical recipe stability.
            perceptual_cudnn_benchmark: Optional cuDNN convolution benchmark
                policy scoped to frozen LPIPS and Gram forward/backward only.
                ``None`` inherits the process setting.
            perceptual_validate_nonnegative_once: Whether pretrained LPIPS
                validates its nonnegative-distance invariant only on the first
                forward. Disabled by default for historical diagnostics.
            video_perceptual_weight: Weight for framewise LPIPS on video reconstruction.
            video_rec_weight: Additional multiplier for the full video reconstruction
                objective, including reconstruction and KL terms.
            video_perceptual_min_frames: Minimum number of frames per video to use for LPIPS
                when adaptive frame-count selection is enabled.
            video_perceptual_max_frames: Maximum number of frames per video to use for LPIPS.
                ``None`` uses all available frames.
            video_perceptual_target_stride_frames: Desired temporal spacing between LPIPS
                supervision frames. When set, the effective frame count becomes
                ``ceil(num_frames / target_stride_frames)`` clamped by the configured
                min/max bounds.
            video_perceptual_chunk_frames: Optional frame chunk size for computing
                video LPIPS. ``None`` computes all selected frames in one call; a
                positive value preserves the all-frame objective while bounding each
                LPIPS/VGG invocation.
            video_perceptual_max_total_pixels: Optional soft spatial compute budget
                for one video's LPIPS supervision. Native frames are sampled
                stratified when their total pixels exceed this budget. The configured
                minimum frame count remains authoritative.
            video_perceptual_sampling: Temporal frame sampler for video LPIPS.
                ``"uniform"`` preserves evenly spaced deterministic sampling.
                ``"stratified"`` samples one frame per temporal bin.
            video_perceptual_jitter: Whether ``"stratified"`` sampling should draw a
                random frame inside each bin instead of the deterministic bin center.
            video_gram_weight: Weight for I3D Gram-style video reconstruction loss.
            video_feature_weight: Weight for I3D feature reconstruction loss.
            video_i3d_checkpoint_path: Path to the pretrained I3D checkpoint used by
                video Gram/feature loss. Set to ``None`` only for tests or ablations.
            video_i3d_crop_num_frames: Number of contiguous frames sampled for I3D loss.
            video_i3d_crop_size: Spatial crop size sampled for I3D loss.
            video_i3d_feature_layers: I3D intermediate feature indices used for the
                Gram/feature losses. ``None`` matches AToken's first two feature maps.
            clip_weight: Weight for CLIP perceptual loss.
            gram_weight: Weight for Gram matrix style loss.
            gram_spatial_mode: Spatial view used by image Gram loss.
                ``"shared_crop"`` preserves its historical paired crop;
                ``"native_bucket"`` uses reconstruction bucket resolution.
            itc_weight: Weight for image-text contrastive loss.
            itd_weight: Weight for image-text distillation loss.
            post_itd_weight: Weight for post-encoder ITD loss.
            gen_weight: Overall generator loss weight.
            use_itc_loss: Whether to use image-text contrastive loss.
            use_itd_loss: Whether to use image-text distillation loss.
            use_post_itd_loss: Whether to use post-encoder ITD loss.
            use_disc_loss: Whether to use discriminator loss.
            use_rec_loss: Whether to use reconstruction loss.
            use_reg_loss: Whether to use regularization loss.
            normalize_loss: Whether to normalize loss by spatial dimensions.
            disentangle_itc_rec: Whether to disentangle ITC from reconstruction.
            itc_loss_type: Type of ITC loss ("SiglipLoss" or "ClipLoss").
            itd_temperature: Temperature for ITD loss.
            discrete_weight: Weight for commitment/discrete loss.
            use_dual_latent: Whether using dual latent mode.
            discrete_rec_weight: Weight for discrete reconstruction loss.
            outlier_loss_weight: Weight for MovieGen-style latent outlier
                penalty on posterior means. ``0.0`` disables the regularizer.
            outlier_loss_threshold: Scaling factor ``r`` for the per-frame
                channel-wise latent standard deviation threshold.
            outlier_loss_log_only: Compute and log outlier statistics without
                adding the penalty to the optimization objective.
            lcr_loss_weight: Direct weight for SSVAE Local Correlation
                Regularization (LCR) on posterior means. ``0.0`` disables it.
            lcr_loss_threshold: Pearson-correlation saturation target for LCR.
            lcr_loss_log_only: Compute and log LCR statistics without adding
                the hinge penalty to the optimization objective.
            lcr_loss_temporal_layout: Temporal grouping convention for video
                latents. ``"first_frame_spatial"`` reserves the first latent
                frame for 2x2 spatial windows and pairs later frames, matching
                SSVAE's causal codec. ``"uniform"`` pairs frames from the
                beginning for a bidirectional codec; single-frame samples still
                use spatial windows. ``"uniform_with_first_frame_spatial"``
                also pairs from the beginning while retaining the first-frame
                spatial component, isolating temporal alignment from removal of
                spatial regularization.
            lcr_loss_temporal_tail_mode: How to handle an unmatched final
                latent frame after non-overlapping temporal pairs.
                ``"overlap"`` pairs it with the preceding frame; ``"drop"``
                reproduces the paper implementation's complete-window subset.
            lcr_loss_adaptive_weight: Match SSVAE's encoder-gradient norm
                balancing between reconstruction and the raw LCR hinge.
            lcr_loss_adaptive_multiplier: Multiplier applied to the configured
                LCR weight after adaptive gradient-norm balancing.
            lcr_loss_adaptive_max: Maximum detached gradient-norm ratio used by
                adaptive LCR weighting.
            globally_reduce_loss_metrics: Whether loss-local logging metrics
                should be reduced across ranks. This can be disabled when a
                downstream metrics callback already performs global reduction.
            pack_itg_normalization_reductions: Whether weighted-CE denominator
                and logging counts should share one distributed reduction.
            pack_reconstruction_normalization_reductions: Whether reconstruction,
                KL, and outlier normalization counts should share one distributed
                reduction after model forward.
            prefetch_distributed_normalizers_with_gloo: Whether exact ITG and
                reconstruction normalization counts should reduce on a CPU Gloo
                process group while model compute proceeds on CUDA.
            prefetch_distributed_normalizers_with_nccl: Whether exact ITG and
                reconstruction normalization counts should reduce asynchronously
                on a dedicated CUDA stream through the default NCCL process group.
            prefetch_distributed_normalizers_across_accumulation: Whether the
                tokenizer trainer should fetch one full accumulation window and
                launch each normalizer before the first microbatch forward.
            itg_loss_chunk_size: Optional number of flattened next-token positions
                per chunk when computing ITG cross-entropy. ``None`` disables
                chunking and preserves the original single-call behavior.
            use_itg_weighted_ce: Whether to normalize ITG cross-entropy with
                DenseVL-style length weighting instead of a global per-token mean.
            itg_weighted_ce_exponent: Interpolation between global per-token
                normalization (``0``) and per-sample normalization (``1``).
            **kwargs: Additional arguments (ignored).
        """
        super().__init__()

        if itg_loss_chunk_size is not None and itg_loss_chunk_size <= 0:
            raise ValueError(f"itg_loss_chunk_size must be positive when set, got {itg_loss_chunk_size}")
        if use_itg_weighted_ce and not use_itg_loss:
            raise ValueError("use_itg_weighted_ce=True requires use_itg_loss=True.")
        if use_itg_weighted_ce and not 0.0 <= itg_weighted_ce_exponent <= 1.0:
            raise ValueError(
                "itg_weighted_ce_exponent must be in [0, 1] when use_itg_weighted_ce=True, "
                f"got {itg_weighted_ce_exponent}"
            )
        if pack_reconstruction_normalization_reductions and use_dual_latent:
            raise ValueError("Packed reconstruction normalization does not support dual-latent loss.")
        prefetch_distributed_normalizers = (
            prefetch_distributed_normalizers_with_gloo or prefetch_distributed_normalizers_with_nccl
        )
        if prefetch_distributed_normalizers_with_gloo and prefetch_distributed_normalizers_with_nccl:
            raise ValueError("Distributed normalizers cannot prefetch with both Gloo and NCCL.")
        if prefetch_distributed_normalizers and use_dual_latent:
            raise ValueError("Prefetched reconstruction normalization does not support dual-latent loss.")
        if prefetch_distributed_normalizers and (
            pack_itg_normalization_reductions or pack_reconstruction_normalization_reductions
        ):
            raise ValueError("Prefetched normalizers cannot be combined with packed normalization reductions.")
        if prefetch_distributed_normalizers_across_accumulation and not prefetch_distributed_normalizers:
            raise ValueError("Accumulation-window normalizer prefetch requires Gloo or NCCL normalizer prefetch.")
        if video_perceptual_min_frames is not None and video_perceptual_min_frames <= 0:
            raise ValueError(
                f"video_perceptual_min_frames must be positive when set, got {video_perceptual_min_frames}"
            )
        if video_perceptual_max_frames is not None and video_perceptual_max_frames <= 0:
            raise ValueError(
                f"video_perceptual_max_frames must be positive when set, got {video_perceptual_max_frames}"
            )
        if video_perceptual_target_stride_frames is not None and video_perceptual_target_stride_frames <= 0:
            raise ValueError(
                "video_perceptual_target_stride_frames must be positive when set, "
                f"got {video_perceptual_target_stride_frames}"
            )
        if video_perceptual_chunk_frames is not None and video_perceptual_chunk_frames <= 0:
            raise ValueError(
                f"video_perceptual_chunk_frames must be positive when set, got {video_perceptual_chunk_frames}"
            )
        if perceptual_spatial_mode not in SPATIAL_LOSS_MODES:
            raise ValueError(
                f"perceptual_spatial_mode must be one of {sorted(SPATIAL_LOSS_MODES)}, got {perceptual_spatial_mode!r}"
            )
        if gram_spatial_mode not in SPATIAL_LOSS_MODES:
            raise ValueError(
                f"gram_spatial_mode must be one of {sorted(SPATIAL_LOSS_MODES)}, got {gram_spatial_mode!r}"
            )
        if perceptual_max_pixels_per_forward is not None and perceptual_max_pixels_per_forward <= 0:
            raise ValueError(
                f"perceptual_max_pixels_per_forward must be positive when set, got {perceptual_max_pixels_per_forward}"
            )
        if video_perceptual_max_total_pixels is not None and video_perceptual_max_total_pixels <= 0:
            raise ValueError(
                f"video_perceptual_max_total_pixels must be positive when set, got {video_perceptual_max_total_pixels}"
            )
        if (
            video_perceptual_min_frames is not None
            and video_perceptual_max_frames is not None
            and video_perceptual_min_frames > video_perceptual_max_frames
        ):
            raise ValueError(
                "video_perceptual_min_frames cannot exceed video_perceptual_max_frames, "
                f"got {video_perceptual_min_frames} > {video_perceptual_max_frames}"
            )
        if video_perceptual_sampling not in {"uniform", "stratified"}:
            raise ValueError(
                f"video_perceptual_sampling must be 'uniform' or 'stratified', got {video_perceptual_sampling}"
            )
        if video_rec_weight <= 0:
            raise ValueError(f"video_rec_weight must be positive, got {video_rec_weight}")
        if video_gram_weight < 0:
            raise ValueError(f"video_gram_weight must be non-negative, got {video_gram_weight}")
        if video_feature_weight < 0:
            raise ValueError(f"video_feature_weight must be non-negative, got {video_feature_weight}")
        if video_i3d_crop_num_frames <= 0:
            raise ValueError(f"video_i3d_crop_num_frames must be positive, got {video_i3d_crop_num_frames}")
        if video_i3d_crop_size <= 0:
            raise ValueError(f"video_i3d_crop_size must be positive, got {video_i3d_crop_size}")
        if outlier_loss_weight < 0:
            raise ValueError(f"outlier_loss_weight must be non-negative, got {outlier_loss_weight}")
        if outlier_loss_threshold <= 0:
            raise ValueError(f"outlier_loss_threshold must be positive, got {outlier_loss_threshold}")
        if lcr_loss_weight < 0:
            raise ValueError(f"lcr_loss_weight must be non-negative, got {lcr_loss_weight}")
        if not -1.0 <= lcr_loss_threshold <= 1.0:
            raise ValueError(f"lcr_loss_threshold must be in [-1, 1], got {lcr_loss_threshold}")
        if lcr_loss_temporal_layout not in {
            "first_frame_spatial",
            "uniform",
            "uniform_with_first_frame_spatial",
        }:
            raise ValueError(
                "lcr_loss_temporal_layout must be 'first_frame_spatial', 'uniform', or "
                f"'uniform_with_first_frame_spatial', got {lcr_loss_temporal_layout!r}"
            )
        if lcr_loss_temporal_tail_mode not in {"drop", "overlap"}:
            raise ValueError(
                f"lcr_loss_temporal_tail_mode must be 'drop' or 'overlap', got {lcr_loss_temporal_tail_mode!r}"
            )
        if lcr_loss_adaptive_multiplier <= 0:
            raise ValueError(f"lcr_loss_adaptive_multiplier must be positive, got {lcr_loss_adaptive_multiplier}")
        if lcr_loss_adaptive_max <= 0:
            raise ValueError(f"lcr_loss_adaptive_max must be positive, got {lcr_loss_adaptive_max}")
        lcr_enabled = lcr_loss_weight > 0 or lcr_loss_log_only
        if lcr_enabled and not use_reg_loss:
            raise ValueError("LCR requires use_reg_loss=True.")
        if lcr_enabled and lcr_loss_adaptive_weight and not use_rec_loss:
            raise ValueError("Adaptive LCR weighting requires use_rec_loss=True.")

        # Store loss weights
        self.kl_weight = kl_weight
        self.pixel_weight = pixel_weight
        self.perceptual_weight = perceptual_weight
        self.perceptual_spatial_mode: str = perceptual_spatial_mode
        self.perceptual_max_pixels_per_forward: int | None = perceptual_max_pixels_per_forward
        self.perceptual_channels_last: bool = perceptual_channels_last
        self.perceptual_cudnn_benchmark: bool | None = perceptual_cudnn_benchmark
        self.perceptual_validate_nonnegative_once: bool = perceptual_validate_nonnegative_once
        self.video_perceptual_weight = video_perceptual_weight
        self.video_rec_weight = video_rec_weight
        self.video_perceptual_min_frames = video_perceptual_min_frames
        self.video_perceptual_max_frames = video_perceptual_max_frames
        self.video_perceptual_target_stride_frames = video_perceptual_target_stride_frames
        self.video_perceptual_chunk_frames = video_perceptual_chunk_frames
        self.video_perceptual_max_total_pixels: int | None = video_perceptual_max_total_pixels
        self.video_perceptual_sampling = video_perceptual_sampling
        self.video_perceptual_jitter = video_perceptual_jitter
        self.video_gram_weight = video_gram_weight
        self.video_feature_weight = video_feature_weight
        self.video_i3d_checkpoint_path = video_i3d_checkpoint_path
        self.video_i3d_crop_num_frames = video_i3d_crop_num_frames
        self.video_i3d_crop_size = video_i3d_crop_size
        self.video_i3d_feature_layers = video_i3d_feature_layers
        self.clip_weight = clip_weight
        self.gram_weight = gram_weight
        self.gram_spatial_mode: str = gram_spatial_mode
        self.itc_weight = itc_weight
        self.itd_weight = itd_weight
        self.post_itd_weight = post_itd_weight
        self.discrete_weight = discrete_weight
        self.gen_weight = gen_weight
        self.outlier_loss_weight = outlier_loss_weight
        self.outlier_loss_threshold = outlier_loss_threshold
        self.lcr_loss_weight: float = lcr_loss_weight
        self.lcr_loss_threshold: float = lcr_loss_threshold
        self.lcr_loss_temporal_layout: str = lcr_loss_temporal_layout
        self.lcr_loss_temporal_tail_mode: str = lcr_loss_temporal_tail_mode
        self.lcr_loss_adaptive_weight: bool = lcr_loss_adaptive_weight
        self.lcr_loss_adaptive_multiplier: float = lcr_loss_adaptive_multiplier
        self.lcr_loss_adaptive_max: float = lcr_loss_adaptive_max
        self.globally_reduce_loss_metrics = globally_reduce_loss_metrics
        self.pack_itg_normalization_reductions = pack_itg_normalization_reductions
        self.pack_reconstruction_normalization_reductions = pack_reconstruction_normalization_reductions
        self.prefetch_distributed_normalizers_with_gloo = prefetch_distributed_normalizers_with_gloo
        self.prefetch_distributed_normalizers_with_nccl = prefetch_distributed_normalizers_with_nccl
        self.prefetch_distributed_normalizers_across_accumulation = prefetch_distributed_normalizers_across_accumulation
        self._distributed_normalizer_process_group: Any | None = None
        self._distributed_normalizer_cuda_streams: dict[int, torch.cuda.Stream] = {}

        # Store flags
        self.use_rec_loss = use_rec_loss
        self.use_disc_loss = use_disc_loss
        self.use_itc_loss = use_itc_loss
        self.use_reg_loss = use_reg_loss
        self.use_itd_loss = use_itd_loss
        self.use_post_itd_loss = use_post_itd_loss
        self.use_dual_latent = use_dual_latent
        self.discrete_rec_weight = discrete_rec_weight
        self.outlier_loss_log_only = outlier_loss_log_only
        self.lcr_loss_log_only: bool = lcr_loss_log_only
        self.normalize_loss = normalize_loss
        self.disentangle_itc_rec = disentangle_itc_rec

        # Default batch size (updated during forward pass)
        self.batch_size = 1

        # Initialize perceptual loss modules
        if (self.perceptual_weight > 0 or self.video_perceptual_weight > 0) and use_rec_loss:
            self.perceptual_loss = LPIPS(
                channels_last=self.perceptual_channels_last,
                cudnn_benchmark=self.perceptual_cudnn_benchmark,
                validate_nonnegative_once=self.perceptual_validate_nonnegative_once,
            ).eval()

        if self.clip_weight > 0 and use_rec_loss:
            self.clip_loss = load_clip_vision_model_with_activations(pretrained=True)

        if self.gram_weight > 0 and use_rec_loss:
            self.gram_loss = GramMatrixLoss(
                channels_last=self.perceptual_channels_last,
                cudnn_benchmark=self.perceptual_cudnn_benchmark,
            )

        if (self.video_gram_weight > 0 or self.video_feature_weight > 0) and use_rec_loss:
            self.video_i3d_loss = I3DVideoFeatureLoss(
                checkpoint_path=self.video_i3d_checkpoint_path,
                crop_num_frames=self.video_i3d_crop_num_frames,
                crop_size=self.video_i3d_crop_size,
                feature_layers=self.video_i3d_feature_layers,
            )

        # Initialize image-text loss modules
        if self.itc_weight > 0 and use_itc_loss:
            if itc_loss_type == "SiglipLoss":
                self.image_text_loss = SigLipLoss()
            elif itc_loss_type == "ClipLoss":
                self.image_text_loss = ClipLoss()
            else:
                raise ValueError(f"Unknown itc_loss_type: {itc_loss_type}")
        else:
            self.image_text_loss = None

        if self.itd_weight > 0 and use_itd_loss:
            self.itd_loss = SiglipDistilLoss(temperature=itd_temperature)
        else:
            self.itd_loss = None

        # Image-to-text generation loss (configured causal-LM text decoder)
        self.itg_weight = itg_weight
        self.use_itg_loss = use_itg_loss
        self.itg_loss_chunk_size = itg_loss_chunk_size
        self.use_itg_weighted_ce = use_itg_weighted_ce
        self.itg_weighted_ce_exponent = float(itg_weighted_ce_exponent)
        if self.itg_weight > 0 and use_itg_loss:
            # CrossEntropy with ignore_index=-100: automatically ignores vision/padding tokens
            # and sums over valid (caption text) tokens only.
            self.itg_loss_fn = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
        else:
            self.itg_loss_fn = None

        # Dummy parameter for device detection
        self.dummy_param = nn.Parameter(torch.ones(size=[1]))

    def _reconstruction_task_weight(self, task_type: str) -> float:
        """Return the task-specific multiplier for reconstruction and KL losses."""
        if task_type_is(task_type, TaskFamily.VIDEO_RECONSTRUCTION):
            return self.video_rec_weight
        return 1.0

    def _resolve_perceptual_chunk_frames(
        self,
        *,
        height: int,
        width: int,
        configured_frames: int | None,
    ) -> int | None:
        """Combine an optional frame cap with the native VGG pixel budget."""
        pixel_limited_frames: int | None = None
        if self.perceptual_max_pixels_per_forward is not None:
            pixel_limited_frames = max(1, self.perceptual_max_pixels_per_forward // (height * width))
        if configured_frames is None:
            return pixel_limited_frames
        if pixel_limited_frames is None:
            return configured_frames
        return min(configured_frames, pixel_limited_frames)

    def _compute_native_image_feature_loss(
        self,
        img_list: list[torch.Tensor],  # list[[T,C,H,W]]
        rec_list: list[torch.Tensor],  # list[[T,C,H,W]]
        loss_module: nn.Module,
        loss_name: str,
    ) -> torch.Tensor:  # returns: [F]
        """Compute a native-resolution image feature loss with shape-aware batching."""
        if len(img_list) != len(rec_list):
            raise ValueError(
                f"Native image {loss_name} requires paired sample counts, got {len(img_list)} and {len(rec_list)}."
            )

        grouped_frames: dict[
            tuple[int, int, int, torch.device, torch.dtype],
            list[tuple[int, torch.Tensor, torch.Tensor]],
        ] = {}
        flat_frame_index = 0
        for sample_index, (img_sample, rec_sample) in enumerate(zip(img_list, rec_list, strict=True)):
            if img_sample.ndim != 4 or rec_sample.ndim != 4:
                raise ValueError(
                    f"Native image {loss_name} expects [T,C,H,W] tensors, "
                    f"got sample {sample_index}: {tuple(img_sample.shape)} and {tuple(rec_sample.shape)}."
                )
            if img_sample.shape != rec_sample.shape:
                raise ValueError(
                    f"Native image {loss_name} requires identical target/reconstruction shapes, "
                    f"got sample {sample_index}: {tuple(img_sample.shape)} and {tuple(rec_sample.shape)}."
                )
            if img_sample.device != rec_sample.device or img_sample.dtype != rec_sample.dtype:
                raise ValueError(
                    f"Native image {loss_name} requires matching target/reconstruction devices and dtypes, "
                    f"got sample {sample_index}: {img_sample.device}/{img_sample.dtype} and "
                    f"{rec_sample.device}/{rec_sample.dtype}."
                )
            _, channels, height, width = img_sample.shape
            group_key = (channels, height, width, img_sample.device, img_sample.dtype)
            group = grouped_frames.setdefault(group_key, [])
            for frame_index in range(img_sample.shape[0]):
                img_frame = img_sample[frame_index]  # [C,H,W]
                rec_frame = rec_sample[frame_index]  # [C,H,W]
                group.append((flat_frame_index, img_frame, rec_frame))
                flat_frame_index += 1

        if flat_frame_index == 0:
            raise ValueError(f"Native image {loss_name} requires at least one frame.")

        ordered_frame_losses: list[torch.Tensor | None] = [None] * flat_frame_index
        for (_, height, width, _, _), frames in grouped_frames.items():
            chunk_frames = self._resolve_perceptual_chunk_frames(
                height=height,
                width=width,
                configured_frames=None,
            )
            resolved_chunk_frames = len(frames) if chunk_frames is None else chunk_frames
            for start_index in range(0, len(frames), resolved_chunk_frames):
                frame_chunk = frames[start_index : start_index + resolved_chunk_frames]
                img_chunk = stack_with_bounded_inputs([entry[1] for entry in frame_chunk], dim=0)  # [Fc,C,H,W]
                rec_chunk = stack_with_bounded_inputs([entry[2] for entry in frame_chunk], dim=0)  # [Fc,C,H,W]
                frame_loss = loss_module(img_chunk, rec_chunk)  # [Fc,...]
                if frame_loss.ndim == 0 or frame_loss.shape[0] != len(frame_chunk):
                    raise ValueError(
                        f"Native image {loss_name} must return one value per frame, "
                        f"got output shape {tuple(frame_loss.shape)} for {len(frame_chunk)} frames."
                    )
                frame_values = frame_loss.float().reshape(len(frame_chunk), -1).mean(dim=1)  # [Fc]
                for chunk_index, (original_index, _, _) in enumerate(frame_chunk):
                    ordered_frame_losses[original_index] = frame_values[chunk_index]  # []

        if any(frame_loss is None for frame_loss in ordered_frame_losses):
            raise RuntimeError(f"Native image {loss_name} did not produce every requested frame loss.")
        return stack_with_bounded_inputs(
            [frame_loss for frame_loss in ordered_frame_losses if frame_loss is not None],
            dim=0,
        )  # [F]

    def _resolve_video_perceptual_num_frames(self, num_frames: int, frame_pixels: int | None = None) -> int:
        """Resolve how many frames should contribute to video LPIPS."""
        if self.video_perceptual_target_stride_frames is None:
            effective_frames = self.video_perceptual_max_frames or num_frames
        else:
            effective_frames = (num_frames + self.video_perceptual_target_stride_frames - 1) // (
                self.video_perceptual_target_stride_frames
            )

        if self.video_perceptual_min_frames is not None:
            effective_frames = max(effective_frames, self.video_perceptual_min_frames)
        if self.video_perceptual_max_frames is not None:
            effective_frames = min(effective_frames, self.video_perceptual_max_frames)
        if self.video_perceptual_max_total_pixels is not None and frame_pixels is not None:
            pixel_limited_frames = max(1, self.video_perceptual_max_total_pixels // frame_pixels)
            if self.video_perceptual_min_frames is not None:
                pixel_limited_frames = max(pixel_limited_frames, self.video_perceptual_min_frames)
            effective_frames = min(effective_frames, pixel_limited_frames)
        return min(num_frames, effective_frames)

    def _select_video_perceptual_frame_indices(
        self,
        num_frames: int,
        device: torch.device,
        frame_pixels: int | None = None,
    ) -> torch.Tensor:  # returns: [Ts]
        """Select temporal indices for video LPIPS frame sampling."""
        effective_frames = self._resolve_video_perceptual_num_frames(num_frames, frame_pixels)
        if effective_frames >= num_frames:
            return torch.arange(num_frames, device=device, dtype=torch.long)  # [T]

        if self.video_perceptual_sampling == "uniform":
            frame_indices = torch.linspace(0, num_frames - 1, steps=effective_frames, device=device)  # [Ts]
            return torch.round(frame_indices).to(dtype=torch.long)  # [Ts]

        bin_ids = torch.arange(effective_frames, device=device, dtype=torch.long)  # [Ts]
        starts = torch.div(bin_ids * num_frames, effective_frames, rounding_mode="floor")  # [Ts]
        ends = torch.div((bin_ids + 1) * num_frames, effective_frames, rounding_mode="floor")  # [Ts]
        ends = torch.maximum(ends, starts + 1)  # [Ts]

        if self.video_perceptual_jitter:
            widths = ends - starts  # [Ts]
            offsets = torch.floor(torch.rand(effective_frames, device=device) * widths.to(dtype=torch.float32)).to(
                dtype=torch.long
            )  # [Ts]
            return starts + offsets  # [Ts]

        return starts + torch.div(ends - starts - 1, 2, rounding_mode="floor")  # [Ts]

    @staticmethod
    def _select_video_perceptual_frames_with_indices(
        video: torch.Tensor,
        frame_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Select the provided temporal indices for framewise video LPIPS."""
        if video.ndim != 4:
            raise ValueError(f"Expected video tensor with shape [T, C, H, W], got {tuple(video.shape)}")
        return video.index_select(0, frame_indices)  # [Ts,C,H,W]

    def _compute_video_perceptual_raw_loss(
        self,
        sampled_img: torch.Tensor,
        sampled_rec: torch.Tensor,
    ) -> torch.Tensor:
        """Compute mean video LPIPS over selected frames, optionally in chunks."""
        if sampled_img.shape[0] == 0:
            raise ValueError("Video perceptual loss requires at least one selected frame.")

        chunk_frames = self._resolve_perceptual_chunk_frames(
            height=sampled_img.shape[-2],
            width=sampled_img.shape[-1],
            configured_frames=self.video_perceptual_chunk_frames,
        )
        if chunk_frames is not None and chunk_frames <= 0:
            raise ValueError(f"video_perceptual_chunk_frames must be positive when set, got {chunk_frames}")
        if chunk_frames is None or sampled_img.shape[0] <= chunk_frames:
            frame_lpips = self.perceptual_loss(sampled_img, sampled_rec)  # [T,1,1,1]
            return frame_lpips.float().mean()  # []

        loss_sum = sampled_img.new_zeros((), dtype=torch.float32)  # []
        loss_count = 0
        for start_idx in range(0, sampled_img.shape[0], chunk_frames):
            end_idx = min(start_idx + chunk_frames, sampled_img.shape[0])
            img_chunk = sampled_img[start_idx:end_idx]  # [Tc,C,H,W]
            rec_chunk = sampled_rec[start_idx:end_idx]  # [Tc,C,H,W]
            frame_lpips = self.perceptual_loss(img_chunk, rec_chunk)  # [Tc,1,1,1]
            loss_sum = loss_sum + frame_lpips.float().sum()  # []
            loss_count += frame_lpips.numel()

        return loss_sum / loss_count  # []

    def chunk_loss(
        self,
        loss: torch.Tensor,
        rec_loss: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Chunk loss tensor to match reconstruction loss list.

        Args:
            loss: Loss tensor to chunk.
            rec_loss: List of reconstruction loss tensors.

        Returns:
            List of chunked loss tensors.
        """
        start_idx = 0
        loss_chunks = []
        for rec in rec_loss:
            chunk_size = rec.shape[0]
            chunk = loss[start_idx : start_idx + chunk_size]
            loss_chunks.append(chunk)
            start_idx += chunk_size
        return loss_chunks

    def _compute_itg_loss_sum(
        self,
        flat_logits: torch.Tensor,
        flat_targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact summed ITG cross-entropy, optionally in token chunks.

        Args:
            flat_logits: Flattened next-token logits with shape ``[N, vocab]``.
            flat_targets: Flattened next-token targets with shape ``[N]``.

        Returns:
            Summed cross-entropy over all valid tokens.
        """
        if self.itg_loss_fn is None:
            raise RuntimeError("ITG loss function is not initialized.")

        if self.itg_loss_chunk_size is None or flat_logits.shape[0] <= self.itg_loss_chunk_size:
            return self.itg_loss_fn(flat_logits, flat_targets)

        itg_loss_sum = flat_logits.new_zeros((), dtype=flat_logits.dtype)
        for start_idx in range(0, flat_logits.shape[0], self.itg_loss_chunk_size):
            end_idx = min(start_idx + self.itg_loss_chunk_size, flat_logits.shape[0])
            itg_loss_sum = itg_loss_sum + self.itg_loss_fn(
                flat_logits[start_idx:end_idx],
                flat_targets[start_idx:end_idx],
            )
        return itg_loss_sum

    def set_distributed_normalizer_process_group(self, process_group: Any) -> None:
        """Attach the CPU process group used by opt-in normalizer prefetch."""
        self._distributed_normalizer_process_group = process_group

    def _launch_prefetched_normalizer(
        self,
        local_values: torch.Tensor,
        *,
        target_device: torch.device | None = None,
    ) -> PrefetchedDistributedNormalizer:
        """Launch one exact normalizer reduction before model compute."""
        resolved_target_device = local_values.device if target_device is None else target_device
        local_values_cpu = local_values.detach().to(device="cpu", dtype=torch.float32).clone()  # [K] | []
        if self.prefetch_distributed_normalizers_with_nccl:
            if resolved_target_device.type != "cuda":
                raise ValueError(
                    f"NCCL normalizer prefetch requires a CUDA target device, got {resolved_target_device}."
                )
            device_index = (
                torch.cuda.current_device() if resolved_target_device.index is None else resolved_target_device.index
            )
            cuda_stream = self._distributed_normalizer_cuda_streams.get(device_index)
            if cuda_stream is None:
                cuda_stream = torch.cuda.Stream(device=resolved_target_device)
                self._distributed_normalizer_cuda_streams[device_index] = cuda_stream
            with torch.cuda.device(resolved_target_device), torch.cuda.stream(cuda_stream):
                global_values_device = local_values_cpu.to(device=resolved_target_device)  # [K] | []
                work = dist.all_reduce(global_values_device, async_op=True) if dist.is_initialized() else None
            return PrefetchedDistributedNormalizer(
                local_values_cpu=local_values_cpu,
                global_values_device=global_values_device,
                target_device=resolved_target_device,
                work=work,
            )

        global_values_cpu = local_values_cpu.clone()  # [K] | []
        work = None
        if dist.is_initialized():
            if self._distributed_normalizer_process_group is None:
                raise RuntimeError("Gloo normalizer prefetch is enabled without a configured process group.")
            work = dist.all_reduce(
                global_values_cpu,
                group=self._distributed_normalizer_process_group,
                async_op=True,
            )
        return PrefetchedDistributedNormalizer(
            local_values_cpu=local_values_cpu,
            global_values_cpu=global_values_cpu,
            target_device=resolved_target_device,
            work=work,
        )

    def _compute_itg_normalization_stats(
        self,
        text_targets: torch.Tensor,
        segment_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute target-only token, weighted-denominator, and sample counts."""
        if text_targets.ndim != 2:
            raise ValueError(f"text_targets must have shape [B,S], got {tuple(text_targets.shape)}.")
        if segment_ids is not None and segment_ids.shape != text_targets.shape:
            raise ValueError(
                f"segment_ids shape {tuple(segment_ids.shape)} must match text_targets {tuple(text_targets.shape)}."
            )

        shift_targets = text_targets[:, 1:]  # [B,S-1]
        valid_mask = shift_targets != -100  # [B,S-1]
        if segment_ids is not None:
            same_segment = (segment_ids[:, 1:] >= 0) & (segment_ids[:, :-1] >= 0)  # [B,S-1]
            same_segment &= segment_ids[:, 1:] == segment_ids[:, :-1]
            valid_mask &= same_segment

        num_valid_tokens = valid_mask.sum().to(dtype=torch.float32)  # []
        if segment_ids is None:
            sample_valid_counts = valid_mask.sum(dim=1)  # [B]
            sample_valid_counts = sample_valid_counts[sample_valid_counts > 0]
        else:
            batch_size, sequence_length = text_targets.shape
            batch_offsets = torch.arange(
                batch_size,
                device=text_targets.device,
                dtype=torch.long,
            )[:, None] * (sequence_length + 1)  # [B,1]
            sample_ids = batch_offsets + segment_ids[:, 1:].long()  # [B,S-1]
            valid_sample_ids = sample_ids[valid_mask]  # [N]
            if valid_sample_ids.numel() == 0:
                sample_valid_counts = valid_sample_ids.new_empty((0,), dtype=torch.long)
            else:
                _, sample_valid_counts = torch.unique(valid_sample_ids, sorted=True, return_counts=True)

        sample_valid_counts_float = sample_valid_counts.to(dtype=torch.float32)  # [M]
        if self.use_itg_weighted_ce:
            weighted_denominator = sample_valid_counts_float.pow(1.0 - self.itg_weighted_ce_exponent).sum()  # []
        else:
            weighted_denominator = num_valid_tokens.clone()  # []
        num_valid_samples = text_targets.new_tensor(float(sample_valid_counts.numel()), dtype=torch.float32)  # []
        return torch.stack([num_valid_tokens, weighted_denominator, num_valid_samples])  # [3]

    def prepare_itg_distributed_normalizer(
        self,
        text_targets: torch.Tensor,
        segment_ids: torch.Tensor | None,
        *,
        target_device: torch.device | None = None,
    ) -> PrefetchedDistributedNormalizer | None:
        """Reduce exact target statistics while decoder compute runs."""
        if (
            not self.prefetch_distributed_normalizers_with_gloo and not self.prefetch_distributed_normalizers_with_nccl
        ) or not self.use_itg_loss:
            return None
        local_stats = self._compute_itg_normalization_stats(text_targets, segment_ids)  # [3]
        return self._launch_prefetched_normalizer(local_stats, target_device=target_device)

    def prepare_commitment_distributed_normalizer(
        self,
        num_tokens: int,
        *,
        target_device: torch.device | None = None,
    ) -> PrefetchedDistributedNormalizer | None:
        """Reduce the RQ token count on CPU while tokenizer compute proceeds."""
        if not self.prefetch_distributed_normalizers_with_gloo and not self.prefetch_distributed_normalizers_with_nccl:
            return None
        if isinstance(num_tokens, bool) or num_tokens <= 0:
            raise ValueError(f"Commitment-loss token count must be positive, got {num_tokens}.")

        resolved_target_device = self.dummy_param.device if target_device is None else target_device
        local_count = torch.tensor(float(num_tokens), dtype=torch.float32)  # []
        return self._launch_prefetched_normalizer(local_count, target_device=resolved_target_device)

    @staticmethod
    def _normalize_commitment_loss(
        commit_loss: torch.Tensor,
        num_tokens: int,
        distributed_normalizer: PrefetchedDistributedNormalizer | None,
    ) -> torch.Tensor:
        """Scale a local RQ mean so DDP averaging produces the global token mean."""
        if isinstance(num_tokens, bool) or num_tokens <= 0:
            raise ValueError(f"Commitment-loss token count must be positive, got {num_tokens}.")

        local_count = commit_loss.new_tensor(float(num_tokens), dtype=torch.float32)  # []
        if distributed_normalizer is None:
            global_count = local_count.clone()  # []
            if dist.is_initialized():
                dist.all_reduce(global_count)
        else:
            global_count = distributed_normalizer.wait()  # []
            if global_count.numel() != 1:
                raise ValueError(
                    "Commitment-loss distributed normalizer must contain one token count, "
                    f"got shape {tuple(global_count.shape)}."
                )
            global_count = global_count.reshape(())  # []

            prefetched_local_count = distributed_normalizer.local_values_cpu  # [...]
            if prefetched_local_count.numel() != 1:
                raise ValueError(
                    "Commitment-loss distributed normalizer must retain one local token count, "
                    f"got shape {tuple(prefetched_local_count.shape)}."
                )
            prefetched_num_tokens = float(prefetched_local_count.item())
            if prefetched_num_tokens != float(num_tokens):
                raise ValueError(
                    "Prefetched commitment-loss local token count does not match the actual quantizer input: "
                    f"prefetched {prefetched_num_tokens:g}, actual {num_tokens}."
                )

        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if world_size == 1:
            return commit_loss

        valid_global_count = (global_count > 0).to(dtype=local_count.dtype)  # []
        local_scale = float(world_size) * local_count / global_count.clamp(min=1.0) * valid_global_count  # []
        return commit_loss * local_scale  # []

    @staticmethod
    def _count_sparse_outlier_groups(input_coords: torch.Tensor) -> int:
        """Return the sparse ``(batch, time)`` groups used by outlier loss."""
        if input_coords.ndim != 2 or input_coords.shape[1] < 2:
            raise ValueError(f"Sparse input coordinates must have shape [N,D>=2], got {tuple(input_coords.shape)}.")
        valid_coords = input_coords[(input_coords >= 0).all(dim=1)]  # [Nv,D]
        if valid_coords.numel() == 0:
            return 0
        group_coords = valid_coords[:, :2].to(dtype=torch.long)  # [Nv,2]
        return int(torch.unique(group_coords, dim=0).shape[0])

    def prepare_reconstruction_distributed_normalizer(
        self,
        *,
        input_features: torch.Tensor,
        input_coords: torch.Tensor,
        num_reconstruction_samples: int,
        target_device: torch.device | None = None,
    ) -> PrefetchedDistributedNormalizer | None:
        """Reduce exact reconstruction counts before encoder and decoder compute."""
        if (
            (
                not self.prefetch_distributed_normalizers_with_gloo
                and not self.prefetch_distributed_normalizers_with_nccl
            )
            or not self.use_rec_loss
            or self.use_dual_latent
        ):
            return None
        if num_reconstruction_samples <= 0:
            raise ValueError(f"num_reconstruction_samples must be positive, got {num_reconstruction_samples}.")
        if input_features.ndim < 1:
            raise ValueError(f"Sparse input features must have at least one dimension, got {input_features.ndim}.")
        if input_features.shape[0] != input_coords.shape[0]:
            raise ValueError(
                f"Sparse input feature and coordinate rows must match, got "
                f"{input_features.shape[0]} and {input_coords.shape[0]}."
            )

        # The tokenizer encoder and projection preserve sparse rows and coordinates,
        # so these input counts exactly match the posterior loss layout.
        kl_element_count = int(input_features.shape[0])
        outlier_group_count = (
            self._count_sparse_outlier_groups(input_coords)
            if self.outlier_loss_weight > 0 or self.outlier_loss_log_only
            else 0
        )
        local_counts = input_features.new_tensor(
            [num_reconstruction_samples, kl_element_count, outlier_group_count],
            dtype=torch.float32,
        )  # [3]
        return self._launch_prefetched_normalizer(local_counts, target_device=target_device)

    def _compute_itg_token_losses(
        self,
        flat_logits: torch.Tensor,
        flat_targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-token ITG cross-entropy, optionally in chunks.

        Args:
            flat_logits: Flattened next-token logits with shape ``[N, vocab]``.
            flat_targets: Flattened next-token targets with shape ``[N]``.

        Returns:
            Cross-entropy for each flattened position with ignored targets set to zero.
        """
        if self.itg_loss_fn is None:
            raise RuntimeError("ITG loss function is not initialized.")

        valid_indices = (flat_targets != -100).nonzero(as_tuple=True)[0]  # [N_valid]
        # Preserve a differentiable zero for ignored positions without casting
        # the full [N, vocab] tensor to FP32.
        token_losses = flat_logits[:, 0].float() * 0.0  # [N]
        if valid_indices.numel() == 0:
            return token_losses

        chunk_size = self.itg_loss_chunk_size or valid_indices.numel()
        for start_idx in range(0, valid_indices.numel(), chunk_size):
            chunk_indices = valid_indices[start_idx : start_idx + chunk_size]  # [n]
            chunk_logits = flat_logits.index_select(0, chunk_indices).float()  # [n,vocab]
            chunk_targets = flat_targets.index_select(0, chunk_indices)  # [n]
            chunk_losses = F.cross_entropy(
                chunk_logits,
                chunk_targets,
                reduction="none",
            )  # [n]
            token_losses = token_losses.index_copy(0, chunk_indices, chunk_losses)  # [N]
        return token_losses  # [N]

    def _compute_itg_token_losses_from_hidden_states(
        self,
        flat_hidden_states: torch.Tensor,
        flat_targets: torch.Tensor,
        output_projection: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project valid decoder states in bounded chunks and compute token CE.

        Each projection/CE chunk is activation-checkpointed so backward holds at
        most one ``[chunk,vocab]`` tensor rather than retaining every chunk's
        vocabulary activations until the final loss backward.

        Args:
            flat_hidden_states: Flattened next-token states with shape ``[N,D]``.
            flat_targets: Flattened next-token targets with shape ``[N]``.
            output_projection: Language-model vocabulary projection.

        Returns:
            Per-position cross-entropy with ignored positions set to zero, and
            the detached count of correctly predicted valid tokens.
        """
        if self.itg_loss_fn is None:
            raise RuntimeError("ITG loss function is not initialized.")
        if self.itg_loss_chunk_size is None:
            raise RuntimeError("Hidden-state ITG projection requires itg_loss_chunk_size to be configured.")

        valid_indices = (flat_targets != -100).nonzero(as_tuple=True)[0]  # [N_valid]
        token_losses = flat_hidden_states[:, 0].float() * 0.0  # [N]
        correct_count = token_losses.new_zeros(())  # []
        if valid_indices.numel() == 0:
            # Retain a zero-gradient connection to the LM head for rare empty
            # supervision batches, matching the dense-logit execution graph.
            empty_logits = output_projection(flat_hidden_states[:0])  # [0,Vocab]
            token_losses = token_losses + empty_logits.float().sum() * 0.0  # [N]
            return token_losses, correct_count

        def _project_and_compute(
            chunk_hidden_states: torch.Tensor,
            chunk_targets: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            chunk_logits = output_projection(chunk_hidden_states).float()  # [n,Vocab]
            chunk_losses = F.cross_entropy(chunk_logits, chunk_targets, reduction="none")  # [n]
            with torch.no_grad():
                chunk_predictions = chunk_logits.argmax(dim=-1)  # [n]
                chunk_correct = (chunk_predictions == chunk_targets).float().sum()  # []
            return chunk_losses, chunk_correct

        for start_idx in range(0, valid_indices.numel(), self.itg_loss_chunk_size):
            chunk_indices = valid_indices[start_idx : start_idx + self.itg_loss_chunk_size]  # [n]
            chunk_hidden_states = flat_hidden_states.index_select(0, chunk_indices)  # [n,D]
            chunk_targets = flat_targets.index_select(0, chunk_indices)  # [n]
            if torch.is_grad_enabled():
                chunk_losses, chunk_correct = checkpoint_utils.checkpoint(
                    _project_and_compute,
                    chunk_hidden_states,
                    chunk_targets,
                    use_reentrant=False,
                )  # [n], []
            else:
                chunk_losses, chunk_correct = _project_and_compute(  # [n], []
                    chunk_hidden_states,
                    chunk_targets,
                )
            token_losses = token_losses.index_copy(0, chunk_indices, chunk_losses)  # [N]
            correct_count = correct_count + chunk_correct  # []
        return token_losses, correct_count

    def _compute_weighted_itg_loss_parts(
        self,
        shift_logits: torch.Tensor,
        shift_targets: torch.Tensor,
        segment_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute DenseVL-style weighted ITG numerator and denominator.

        The exponent interpolates between global per-token CE and per-sample CE:
        ``sum_i loss_i / n_i^e`` divided by ``sum_i n_i^(1-e)``.

        Args:
            shift_logits: Next-token logits with shape ``[B,T,vocab]``.
            shift_targets: Next-token targets with shape ``[B,T]``.
            segment_ids: Optional packed-sequence segment IDs with shape ``[B,T+1]``.

        Returns:
            Local numerator, local denominator, local non-empty sample count, and
            local summed token loss.
        """
        vocab_size = shift_logits.shape[-1]
        flat_logits = shift_logits.reshape(-1, vocab_size)  # [B*T,vocab]
        flat_targets = shift_targets.reshape(-1).long()  # [B*T]
        flat_token_losses = self._compute_itg_token_losses(flat_logits, flat_targets)  # [B*T]
        token_losses = flat_token_losses.view_as(shift_targets)  # [B,T]
        return self._compute_weighted_itg_loss_parts_from_token_losses(
            token_losses=token_losses,
            shift_targets=shift_targets,
            segment_ids=segment_ids,
        )

    def _compute_weighted_itg_loss_parts_from_token_losses(
        self,
        token_losses: torch.Tensor,
        shift_targets: torch.Tensor,
        segment_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Aggregate token losses with DenseVL-style per-sample weighting.

        Args:
            token_losses: Per-token cross-entropy with shape ``[B,T]``.
            shift_targets: Next-token targets with shape ``[B,T]``.
            segment_ids: Optional packed-sequence segment IDs with shape ``[B,T+1]``.

        Returns:
            Local numerator, local denominator, local non-empty sample count, and
            local summed token loss.
        """
        valid_mask = shift_targets != -100  # [B,T]
        itg_loss_sum = token_losses.sum()  # []

        sample_loss_sums: list[torch.Tensor] = []
        sample_valid_counts: list[torch.Tensor] = []

        if segment_ids is None:
            for batch_idx in range(shift_targets.shape[0]):
                row_valid_mask = valid_mask[batch_idx]  # [T]
                row_valid_count = row_valid_mask.sum().to(dtype=token_losses.dtype)  # []
                if int(row_valid_count.detach().cpu().item()) == 0:
                    continue
                sample_loss_sums.append((token_losses[batch_idx] * row_valid_mask.to(token_losses.dtype)).sum())  # []
                sample_valid_counts.append(row_valid_count)  # []
        else:
            shift_segments = segment_ids[..., 1:]  # [B,T]
            for batch_idx in range(shift_targets.shape[0]):
                row_segments = shift_segments[batch_idx]  # [T]
                row_valid_mask = valid_mask[batch_idx]  # [T]
                valid_segments = torch.unique(row_segments[row_valid_mask], sorted=True)  # [M]
                for segment_value in valid_segments:
                    segment_mask = row_valid_mask & (row_segments == segment_value)  # [T]
                    segment_valid_count = segment_mask.sum().to(dtype=token_losses.dtype)  # []
                    sample_loss_sums.append((token_losses[batch_idx] * segment_mask.to(token_losses.dtype)).sum())  # []
                    sample_valid_counts.append(segment_valid_count)  # []

        if not sample_loss_sums:
            zero = itg_loss_sum * 0.0  # []
            weighted_denominator = itg_loss_sum.new_zeros(())  # []
            num_valid_samples = itg_loss_sum.new_zeros(())  # []
            return zero, weighted_denominator, num_valid_samples, itg_loss_sum

        sample_loss_sums_tensor = stack_with_bounded_inputs(sample_loss_sums)  # [M]
        sample_valid_counts_tensor = stack_with_bounded_inputs(sample_valid_counts).clamp(min=1.0)  # [M]
        exponent = self.itg_weighted_ce_exponent
        weighted_numerator = (sample_loss_sums_tensor / sample_valid_counts_tensor.pow(exponent)).sum()  # []
        weighted_denominator = sample_valid_counts_tensor.pow(1.0 - exponent).sum()  # []
        num_valid_samples = sample_valid_counts_tensor.new_tensor(float(len(sample_valid_counts)))  # []
        return weighted_numerator, weighted_denominator, num_valid_samples, itg_loss_sum

    def compute_img_rec_loss(
        self,
        rec_loss: list[torch.Tensor],
        img_concat: torch.Tensor,
        rec_concat: torch.Tensor,
        split: str,
        log: dict[str, torch.Tensor],
        img_native: list[torch.Tensor] | None = None,
        rec_native: list[torch.Tensor] | None = None,
        prefix: str = "",
        perceptual_weight: float | None = None,
        clip_weight: float | None = None,
        gram_weight: float | None = None,
    ) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        """Compute image reconstruction losses.

        Args:
            rec_loss: List of per-sample reconstruction losses.
            img_concat: Concatenated original images.
            rec_concat: Concatenated reconstructed images.
            split: Split name for logging.
            log: Dictionary for logging metrics.
            img_native: Original images at the reconstruction bucket resolution.
            rec_native: Reconstructed images at the reconstruction bucket resolution.
            prefix: Prefix for log keys.
            perceptual_weight: Override for perceptual weight.
            clip_weight: Override for CLIP weight.
            gram_weight: Override for Gram weight.

        Returns:
            Tuple of (updated rec_loss list, updated log dict).
        """
        perceptual_weight = perceptual_weight if perceptual_weight is not None else self.perceptual_weight
        clip_weight = clip_weight if clip_weight is not None else self.clip_weight
        gram_weight = gram_weight if gram_weight is not None else self.gram_weight

        # LPIPS perceptual loss
        if perceptual_weight > 0:
            if self.perceptual_spatial_mode == "native_bucket":
                if img_native is None or rec_native is None:
                    raise ValueError("Native-bucket image LPIPS requires native target and reconstruction views.")
                p_loss = self._compute_native_image_feature_loss(
                    img_native,
                    rec_native,
                    self.perceptual_loss,
                    "LPIPS",
                )  # [F]
            else:
                p_loss = self.perceptual_loss(img_concat, rec_concat)  # [F,...]
            if len(p_loss) != len(rec_loss):
                weighted_p_loss = perceptual_weight * self._distributed_mean_over_tensor_elements(p_loss)  # []
                rec_loss = [rec + weighted_p_loss for rec in rec_loss]
            else:
                p_loss_chunk = self.chunk_loss(p_loss, rec_loss)
                rec_loss = [
                    rec + perceptual_weight * p.view(-1, 1, 1, 1).float() for rec, p in zip(rec_loss, p_loss_chunk)
                ]
            log[f"{split}/{prefix}perceptual_loss"] = self._distributed_global_mean_for_logging(
                p_loss,
                reduce_across_ranks=self.globally_reduce_loss_metrics,
            )

        # CLIP perceptual loss
        if clip_weight > 0:
            clip_loss = self.clip_loss(img_concat, rec_concat)
            if len(clip_loss) != len(rec_loss):
                weighted_clip_loss = clip_weight * self._distributed_mean_over_tensor_elements(clip_loss)  # []
                rec_loss = [rec + weighted_clip_loss for rec in rec_loss]
            else:
                clip_loss_chunk = self.chunk_loss(clip_loss, rec_loss)
                rec_loss = [
                    rec + clip_weight * p.view(-1, 1, 1, 1).float() for rec, p in zip(rec_loss, clip_loss_chunk)
                ]
            log[f"{split}/{prefix}clip_loss"] = self._distributed_global_mean_for_logging(
                clip_loss,
                reduce_across_ranks=self.globally_reduce_loss_metrics,
            )

        # Gram matrix style loss
        if gram_weight > 0:
            if self.gram_spatial_mode == "native_bucket":
                if img_native is None or rec_native is None:
                    raise ValueError("Native-bucket image Gram requires native target and reconstruction views.")
                gram_loss = self._compute_native_image_feature_loss(
                    img_native,
                    rec_native,
                    self.gram_loss,
                    "Gram",
                )  # [F]
            else:
                gram_loss = self.gram_loss(img_concat, rec_concat)  # [F]
            if len(gram_loss) != len(rec_loss):
                weighted_gram_loss = gram_weight * self._distributed_mean_over_tensor_elements(gram_loss)  # []
                rec_loss = [rec + weighted_gram_loss for rec in rec_loss]
            else:
                gram_loss_chunk = self.chunk_loss(gram_loss, rec_loss)
                rec_loss = [
                    rec + gram_weight * p.view(-1, 1, 1, 1).float() for rec, p in zip(rec_loss, gram_loss_chunk)
                ]
            log[f"{split}/{prefix}gram_loss"] = self._distributed_global_mean_for_logging(
                gram_loss,
                reduce_across_ranks=self.globally_reduce_loss_metrics,
            )

        return rec_loss, log

    def compute_video_perceptual_loss(
        self,
        img_resize: list[torch.Tensor],  # list[[T,C,H,W]]
        rec_resize: list[torch.Tensor],  # list[[T,C,H,W]]
        split: str,
        log: dict[str, torch.Tensor],
        prefix: str = "",
    ) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        """Compute framewise LPIPS penalties for video reconstruction."""
        if self.video_perceptual_weight <= 0:
            zero = self.dummy_param.new_zeros(())  # []
            return [zero for _ in img_resize], log
        if len(img_resize) != len(rec_resize):
            raise ValueError(
                f"Video perceptual loss requires paired sample counts, got {len(img_resize)} and {len(rec_resize)}."
            )

        raw_losses = []
        per_sample_penalties = []
        for img_video, rec_video in zip(img_resize, rec_resize, strict=True):
            if img_video.ndim != 4 or rec_video.ndim != 4:
                raise ValueError(
                    "Video perceptual loss expects [T,C,H,W] tensors, "
                    f"got {tuple(img_video.shape)} and {tuple(rec_video.shape)}."
                )
            if img_video.shape != rec_video.shape:
                raise ValueError(
                    "Video perceptual inputs must have identical shapes, "
                    f"got {tuple(img_video.shape)} and {tuple(rec_video.shape)}."
                )
            if img_video.device != rec_video.device or img_video.dtype != rec_video.dtype:
                raise ValueError(
                    "Video perceptual inputs must have identical devices and dtypes, "
                    f"got {img_video.device}/{img_video.dtype} and {rec_video.device}/{rec_video.dtype}."
                )

            frame_pixels = img_video.shape[-2] * img_video.shape[-1]
            budget_frame_pixels = frame_pixels if self.video_perceptual_max_total_pixels is not None else None
            selected_frame_count = self._resolve_video_perceptual_num_frames(
                img_video.shape[0],
                budget_frame_pixels,
            )
            if selected_frame_count == img_video.shape[0]:
                sampled_img = img_video  # [T,C,H,W]
                sampled_rec = rec_video  # [T,C,H,W]
            else:
                frame_indices = self._select_video_perceptual_frame_indices(  # [Ts]
                    img_video.shape[0],
                    img_video.device,
                    budget_frame_pixels,
                )
                sampled_img = self._select_video_perceptual_frames_with_indices(  # [Ts,C,H,W]
                    img_video,
                    frame_indices,
                )
                sampled_rec = self._select_video_perceptual_frames_with_indices(  # [Ts,C,H,W]
                    rec_video,
                    frame_indices,
                )
            if sampled_img.shape[0] != sampled_rec.shape[0]:
                raise ValueError(
                    f"Video perceptual inputs must match in time, got {sampled_img.shape[0]} and {sampled_rec.shape[0]}"
                )

            raw_loss = self._compute_video_perceptual_raw_loss(sampled_img, sampled_rec)  # []
            raw_losses.append(raw_loss.detach())
            per_sample_penalties.append(self.video_perceptual_weight * raw_loss)  # []

        if raw_losses:
            log[f"{split}/{prefix}video_perceptual_loss"] = stack_with_bounded_inputs(raw_losses).mean()  # []

        return per_sample_penalties, log

    def compute_video_i3d_loss(
        self,
        img_list: list[torch.Tensor],
        rec_list: list[torch.Tensor],
        split: str,
        log: dict[str, torch.Tensor],
        prefix: str = "",
    ) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        """Compute video Gram and feature penalties over frozen I3D activations."""
        if self.video_gram_weight <= 0 and self.video_feature_weight <= 0:
            zero = self.dummy_param.new_zeros(())
            return [zero for _ in img_list], log

        gram_loss, feature_loss = self.video_i3d_loss(img_list, rec_list)  # [B], [B]
        per_sample_penalties = [
            self.video_gram_weight * gram + self.video_feature_weight * feature
            for gram, feature in zip(gram_loss, feature_loss, strict=True)
        ]
        if self.video_gram_weight > 0:
            log[f"{split}/{prefix}video_i3d_gram_loss"] = self._distributed_global_mean_for_logging(
                gram_loss,
                reduce_across_ranks=self.globally_reduce_loss_metrics,
            )
        if self.video_feature_weight > 0:
            log[f"{split}/{prefix}video_i3d_feature_loss"] = self._distributed_global_mean_for_logging(
                feature_loss,
                reduce_across_ranks=self.globally_reduce_loss_metrics,
            )
        return per_sample_penalties, log

    def compute_reconstruction_loss(
        self,
        img_list: list[torch.Tensor],
        rec_list: list[torch.Tensor],
        img_resize: list[torch.Tensor],
        rec_resize: list[torch.Tensor],
        log: dict[str, torch.Tensor],
        split: str,
        global_sample_count: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute full reconstruction loss.

        Args:
            img_list: List of original images.
            rec_list: List of reconstructed images.
            img_resize: List of resized original images for perceptual loss.
            rec_resize: List of resized reconstructed images for perceptual loss.
            log: Dictionary for logging metrics.
            split: Split name for logging.
            global_sample_count: Optional pre-reduced sample count for exact DDP
                loss normalization without another collective.

        Returns:
            Tuple of (total loss, weighted reconstruction loss).
        """
        # Compute pixel/L1 loss
        rec_loss = [self.pixel_weight * torch.abs(img - rec).float() for img, rec in zip(img_list, rec_list)]

        log[f"{split}/rec_loss"] = sum([r.detach().mean() for r in rec_loss]) / len(rec_loss)

        per_sample_additive_loss = [rec.new_zeros((), dtype=torch.float32) for rec in rec_loss]

        # Add perceptual losses for image reconstruction.
        if not task_type_is(split, TaskFamily.VIDEO_RECONSTRUCTION):
            # CLIP and legacy-mode VGG losses retain the paired crop. Keep this
            # concatenation image-only: native video tensors can be large and
            # video losses do not consume the concatenated allocation.
            img_concat = cat_with_bounded_inputs(img_resize, dim=0)  # [N,C,H,W]
            rec_concat = cat_with_bounded_inputs(rec_resize, dim=0)  # [N,C,H,W]
            rec_loss, log = self.compute_img_rec_loss(
                rec_loss,
                img_concat,
                rec_concat,
                split,
                log,
                img_native=img_list,
                rec_native=rec_list,
            )
        else:
            if self.perceptual_spatial_mode == "native_bucket":
                video_perceptual_views = (img_list, rec_list)
            else:
                video_perceptual_views = (img_resize, rec_resize)
            video_perceptual_loss, log = self.compute_video_perceptual_loss(
                video_perceptual_views[0],
                video_perceptual_views[1],
                split,
                log,
            )
            video_i3d_loss, log = self.compute_video_i3d_loss(img_list, rec_list, split, log)
            per_sample_additive_loss = [
                additive + perceptual + i3d
                for additive, perceptual, i3d in zip(
                    per_sample_additive_loss,
                    video_perceptual_loss,
                    video_i3d_loss,
                    strict=True,
                )
            ]

        # Compute NLL loss
        if self.normalize_loss:
            nll_loss = [rec.mean() + extra for rec, extra in zip(rec_loss, per_sample_additive_loss)]
        else:
            nll_loss = [rec.sum() + extra * rec.numel() for rec, extra in zip(rec_loss, per_sample_additive_loss)]
            self.batch_size = len(nll_loss)

        weighted_rec_loss = sum([r.mean() + extra for r, extra in zip(rec_loss, per_sample_additive_loss)]) / len(
            rec_loss
        )

        # Handle dual latent mode
        if self.use_dual_latent:
            if len(nll_loss) % 2 != 0:
                import warnings

                warnings.warn(
                    f"Dual latent mode expects even batch size, got {len(nll_loss)} samples. "
                    "Loss weighting may be asymmetric.",
                    RuntimeWarning,
                )
            N = len(nll_loss) // 2
            if N == 0:
                N = 1
            # The discrete-path collectives below are conditional; all ranks must
            # agree before any rank enters that branch.
            N_discrete = len(nll_loss) - N
            self._assert_distributed_bool_agreement(
                N_discrete > 0,
                device=nll_loss[0].device,
                context="dual-latent discrete reconstruction samples",
            )
            weighted_nll_loss_c = self._distributed_mean_over_local_samples(nll_loss[:N])
            nll_loss_c_log = self._distributed_global_mean_over_local_samples(
                nll_loss[:N],
                reduce_across_ranks=self.globally_reduce_loss_metrics,
            )
            # For discrete part, divide by the actual number of discrete samples
            if N_discrete > 0:
                weighted_nll_loss_d = self.discrete_rec_weight * self._distributed_mean_over_local_samples(nll_loss[N:])
                nll_loss_d_log = self.discrete_rec_weight * self._distributed_global_mean_over_local_samples(
                    nll_loss[N:],
                    reduce_across_ranks=self.globally_reduce_loss_metrics,
                )
            else:
                weighted_nll_loss_d = 0.0
                nll_loss_d_log = None
            log[f"{split}/nll_loss"] = nll_loss_c_log
            if nll_loss_d_log is not None:
                log[f"{split}/nll_loss_d"] = nll_loss_d_log
            weighted_nll_loss = weighted_nll_loss_c + weighted_nll_loss_d
        else:
            weighted_nll_loss = self._distributed_mean_over_local_samples(
                nll_loss,
                global_count=global_sample_count,
            )
            log[f"{split}/nll_loss"] = self._distributed_global_mean_over_local_samples(
                nll_loss,
                reduce_across_ranks=self.globally_reduce_loss_metrics,
            )

        loss = weighted_nll_loss.to(torch.float32)

        return loss, weighted_rec_loss

    @staticmethod
    def _assert_distributed_bool_agreement(value: bool, device: torch.device, context: str) -> None:
        """Fail fast when a boolean that gates collectives diverges across ranks."""
        if not dist.is_initialized():
            return

        true_rank_count = torch.tensor(float(value), device=device, dtype=torch.float32)  # []
        dist.all_reduce(true_rank_count)
        world_size = dist.get_world_size()
        true_rank_count_int = int(true_rank_count.item())
        if true_rank_count_int not in (0, world_size):
            raise RuntimeError(
                f"Distributed ranks disagree on {context}: {true_rank_count_int}/{world_size} ranks reported true. "
                "This would make collective calls diverge."
            )

    @staticmethod
    def _distributed_mean_over_local_samples(
        sample_losses: list[torch.Tensor],
        *,
        global_count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Average per-sample losses across all ranks without rank-size bias."""
        if len(sample_losses) == 0:
            raise ValueError("sample_losses must be non-empty")

        local_sum = stack_with_bounded_inputs(sample_losses).sum()  # []
        local_count = torch.tensor(float(len(sample_losses)), device=local_sum.device, dtype=torch.float32)
        if global_count is not None:
            world_size = float(dist.get_world_size()) if dist.is_initialized() else 1.0
            return local_sum * (world_size / global_count.clamp(min=1.0))
        if dist.is_initialized():
            reduced_count = local_count.clone()
            dist.all_reduce(reduced_count)
            world_size = float(dist.get_world_size())
            return local_sum * (world_size / reduced_count.clamp(min=1.0))
        return local_sum / local_count.clamp(min=1.0)

    @staticmethod
    def _distributed_global_mean_over_local_samples(
        sample_losses: list[torch.Tensor],
        *,
        reduce_across_ranks: bool = True,
    ) -> torch.Tensor:
        """Return the true global per-sample mean for scalar logging."""
        if len(sample_losses) == 0:
            raise ValueError("sample_losses must be non-empty")

        local_sum = stack_with_bounded_inputs([loss.detach().to(torch.float32) for loss in sample_losses]).sum()  # []
        local_count = torch.tensor(float(len(sample_losses)), device=local_sum.device, dtype=torch.float32)  # []
        if reduce_across_ranks and dist.is_initialized():
            packed_stats = torch.stack([local_sum, local_count])  # [2]
            dist.all_reduce(packed_stats)
            return packed_stats[0] / packed_stats[1].clamp(min=1.0)  # []
        return local_sum / local_count.clamp(min=1.0)  # []

    @staticmethod
    def _distributed_mean_over_tensor_elements(
        values: torch.Tensor,
        *,
        global_count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Average tensor elements across all ranks without rank-size bias under DDP."""
        if values.numel() == 0:
            raise ValueError("values must be non-empty")

        local_sum = values.sum()  # []
        local_count = torch.tensor(float(values.numel()), device=local_sum.device, dtype=torch.float32)  # []
        if global_count is not None:
            world_size = float(dist.get_world_size()) if dist.is_initialized() else 1.0
            return local_sum * (world_size / global_count.clamp(min=1.0))  # []
        if dist.is_initialized():
            reduced_count = local_count.clone()  # []
            dist.all_reduce(reduced_count)
            world_size = float(dist.get_world_size())
            return local_sum * (world_size / reduced_count.clamp(min=1.0))  # []
        return local_sum / local_count.clamp(min=1.0)  # []

    @staticmethod
    def _distributed_global_mean_for_logging(
        values: torch.Tensor,
        *,
        reduce_across_ranks: bool = True,
    ) -> torch.Tensor:
        """Return the true global element mean for scalar logging."""
        if values.numel() == 0:
            raise ValueError("values must be non-empty")

        detached_values = values.detach()  # [...]
        local_sum = detached_values.sum().to(torch.float32)  # []
        local_count = torch.tensor(float(detached_values.numel()), device=local_sum.device, dtype=torch.float32)  # []
        if reduce_across_ranks and dist.is_initialized():
            packed_stats = torch.stack([local_sum, local_count])  # [2]
            dist.all_reduce(packed_stats)
            return packed_stats[0] / packed_stats[1].clamp(min=1.0)  # []
        return local_sum / local_count.clamp(min=1.0)  # []

    @staticmethod
    def _distributed_global_extreme_for_logging(
        value: torch.Tensor,
        op: dist.ReduceOp,
        *,
        reduce_across_ranks: bool = True,
    ) -> torch.Tensor:
        """Return a true global scalar min/max for logging."""
        reduced_value = value.detach().to(torch.float32).clone()  # []
        if reduce_across_ranks and dist.is_initialized():
            dist.all_reduce(reduced_value, op=op)
        return reduced_value

    @staticmethod
    def _distributed_mean_over_tensor_elements_or_zero(
        values: torch.Tensor,
        *,
        global_count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Average tensor elements across ranks, allowing empty local tensors."""
        local_sum = values.sum() if values.numel() > 0 else values.new_zeros((), dtype=torch.float32)  # []
        local_count = torch.tensor(float(values.numel()), device=local_sum.device, dtype=torch.float32)  # []
        if global_count is not None:
            world_size = float(dist.get_world_size()) if dist.is_initialized() else 1.0
            return local_sum * (world_size / global_count.clamp(min=1.0))  # []
        if dist.is_initialized():
            reduced_count = local_count.clone()  # []
            dist.all_reduce(reduced_count)
            world_size = float(dist.get_world_size())
            return local_sum * (world_size / reduced_count.clamp(min=1.0))  # []
        return local_sum / local_count.clamp(min=1.0)  # []

    @staticmethod
    def _distributed_global_mean_for_logging_or_zero(
        values: torch.Tensor,
        *,
        reduce_across_ranks: bool = True,
    ) -> torch.Tensor:
        """Return the true global element mean for logging, allowing empties."""
        local_sum = values.detach().sum().to(torch.float32) if values.numel() > 0 else values.new_zeros(())  # []
        local_count = torch.tensor(float(values.numel()), device=local_sum.device, dtype=torch.float32)  # []
        if reduce_across_ranks and dist.is_initialized():
            packed_stats = torch.stack([local_sum, local_count])  # [2]
            dist.all_reduce(packed_stats)
            return packed_stats[0] / packed_stats[1].clamp(min=1.0)  # []
        return local_sum / local_count.clamp(min=1.0)  # []

    @staticmethod
    def _distributed_global_extreme_for_logging_or_zero(
        values: torch.Tensor,
        op: dist.ReduceOp,
        *,
        reduce_across_ranks: bool = True,
    ) -> torch.Tensor:
        """Return a global scalar min/max for logging, allowing empty local tensors."""
        if op == dist.ReduceOp.MAX:
            fallback_value = -torch.inf
        elif op == dist.ReduceOp.MIN:
            fallback_value = torch.inf
        else:
            raise ValueError(f"Unsupported empty-safe reduction op: {op}")

        if values.numel() > 0:
            reduced_value = (
                values.detach().max().to(torch.float32)
                if op == dist.ReduceOp.MAX
                else values.detach().min().to(torch.float32)
            )  # []
        else:
            reduced_value = values.new_tensor(fallback_value, dtype=torch.float32)  # []
        local_count = torch.tensor(float(values.numel()), device=reduced_value.device, dtype=torch.float32)  # []
        if reduce_across_ranks and dist.is_initialized():
            dist.all_reduce(reduced_value, op=op)
            dist.all_reduce(local_count)
        return torch.where(local_count > 0, reduced_value, reduced_value.new_zeros(()))  # []

    @staticmethod
    def _safe_sqrt_norm(values: torch.Tensor) -> torch.Tensor:  # values: [...], returns [...]
        """Sqrt for norm reductions with finite gradients at exact zero."""
        nonnegative_values = values.clamp_min(0.0)  # [...]
        clamped_values = nonnegative_values.clamp_min(OUTLIER_LOSS_NORM_EPS)  # [...]
        sqrt_values = clamped_values.sqrt()  # [...]
        return torch.where(nonnegative_values > 0, sqrt_values, nonnegative_values)  # [...]

    @staticmethod
    def _posterior_mean_and_coords_for_lcr(posteriors: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Return posterior means and ``[batch, time, height, width, z]`` coordinates."""
        latent_mean = posteriors.mean.float()  # [N,C] or dense channels-first latent
        raw_parameters = getattr(posteriors, "raw_parameters", None)
        if raw_parameters is not None and getattr(raw_parameters, "coords", None) is not None:
            if latent_mean.ndim != 2:
                raise ValueError(
                    f"Sparse posterior means for LCR must have shape [N,C], got {tuple(latent_mean.shape)}."
                )
            coords = raw_parameters.coords.to(device=latent_mean.device)  # [N,D]
            if coords.ndim != 2 or coords.shape[1] < 4 or coords.shape[0] != latent_mean.shape[0]:
                raise ValueError(
                    "Sparse posterior coordinates for LCR must have shape [N,D>=4] and match the mean rows, "
                    f"got mean {tuple(latent_mean.shape)} and coords {tuple(coords.shape)}."
                )
            valid_mask = (coords >= 0).all(dim=1)  # [N]
            return latent_mean[valid_mask], coords[valid_mask].to(dtype=torch.long)  # [Nv,C], [Nv,D]

        if latent_mean.ndim == 5:
            batch_size, num_channels, num_frames, height, width = (int(dim) for dim in latent_mean.shape)
            batch_coords, time_coords, height_coords, width_coords = torch.meshgrid(
                torch.arange(batch_size, device=latent_mean.device, dtype=torch.long),
                torch.arange(num_frames, device=latent_mean.device, dtype=torch.long),
                torch.arange(height, device=latent_mean.device, dtype=torch.long),
                torch.arange(width, device=latent_mean.device, dtype=torch.long),
                indexing="ij",
            )  # each [B,T,H,W]
            zero_coords = torch.zeros_like(batch_coords)  # [B,T,H,W]
            coords = torch.stack(
                [batch_coords, time_coords, height_coords, width_coords, zero_coords],
                dim=-1,
            ).reshape(-1, 5)  # [N,5]
            latent_values = latent_mean.permute(0, 2, 3, 4, 1).reshape(-1, num_channels)  # [N,C]
            return latent_values, coords

        if latent_mean.ndim == 4:
            batch_size, num_channels, height, width = (int(dim) for dim in latent_mean.shape)
            batch_coords, height_coords, width_coords = torch.meshgrid(
                torch.arange(batch_size, device=latent_mean.device, dtype=torch.long),
                torch.arange(height, device=latent_mean.device, dtype=torch.long),
                torch.arange(width, device=latent_mean.device, dtype=torch.long),
                indexing="ij",
            )  # each [B,H,W]
            time_coords = torch.zeros_like(batch_coords)  # [B,H,W]
            zero_coords = torch.zeros_like(batch_coords)  # [B,H,W]
            coords = torch.stack(
                [batch_coords, time_coords, height_coords, width_coords, zero_coords],
                dim=-1,
            ).reshape(-1, 5)  # [N,5]
            latent_values = latent_mean.permute(0, 2, 3, 1).reshape(-1, num_channels)  # [N,C]
            return latent_values, coords

        raise ValueError(
            "LCR requires sparse [N,C], dense image [B,C,H,W], or dense video [B,C,T,H,W] posterior means; "
            f"got {tuple(latent_mean.shape)}."
        )

    @staticmethod
    def _complete_window_correlation_parts(
        pearson_vectors: torch.Tensor,
        group_coords: torch.Tensor,
        expected_tokens_per_window: int,
    ) -> LocalCorrelationWindowParts:
        """Sum mean pairwise correlations over complete coordinate windows in linear memory."""
        if pearson_vectors.shape[0] != group_coords.shape[0]:
            raise ValueError(
                "LCR window features and group-coordinate rows must match, "
                f"got {pearson_vectors.shape[0]} and {group_coords.shape[0]}."
            )
        if pearson_vectors.shape[0] == 0:
            zero = pearson_vectors.new_zeros((), dtype=torch.float32)  # []
            return LocalCorrelationWindowParts(correlation_sum=zero, window_count=zero.detach().clone())

        _unique_group_coords, inverse_indices, group_counts = torch.unique(
            group_coords,
            dim=0,
            sorted=True,
            return_inverse=True,
            return_counts=True,
        )  # [G,Dg], [N], [G]
        num_groups = int(group_counts.shape[0])
        num_channels = int(pearson_vectors.shape[1])
        scatter_indices = inverse_indices[:, None].expand(-1, num_channels)  # [N,C]
        group_vector_sums = pearson_vectors.new_zeros((num_groups, num_channels))  # [G,C]
        group_vector_sums.scatter_add_(0, scatter_indices, pearson_vectors)  # [G,C]
        token_squared_norms = pearson_vectors.pow(2).sum(dim=1)  # [N]
        group_squared_norm_sums = pearson_vectors.new_zeros((num_groups,))  # [G]
        group_squared_norm_sums.scatter_add_(0, inverse_indices, token_squared_norms)  # [G]

        # ||sum_i v_i||^2 - sum_i ||v_i||^2 is the ordered off-diagonal
        # dot-product sum. Dividing by n(n-1) exactly matches the mean upper-
        # triangle Pearson correlation without constructing [G,n,n].
        ordered_pair_sums = group_vector_sums.pow(2).sum(dim=1) - group_squared_norm_sums  # [G]
        group_counts_float = group_counts.to(dtype=torch.float32)  # [G]
        ordered_pair_counts = group_counts_float * (group_counts_float - 1.0)  # [G]
        group_correlations = ordered_pair_sums / ordered_pair_counts.clamp(min=1.0)  # [G]
        complete_group_mask = group_counts == expected_tokens_per_window  # [G]
        complete_correlations = group_correlations[complete_group_mask]  # [Gc]
        correlation_sum = complete_correlations.sum()  # []
        window_count = complete_correlations.new_tensor(float(complete_correlations.numel()))  # []
        return LocalCorrelationWindowParts(correlation_sum=correlation_sum, window_count=window_count)

    @staticmethod
    def _distributed_lcr_correlation_mean(
        local_sum: torch.Tensor,
        global_sum: torch.Tensor,
        global_count: torch.Tensor,
    ) -> torch.Tensor:
        """Expose a global correlation value with the exact DDP-local gradient scale."""
        world_size = float(dist.get_world_size()) if dist.is_initialized() else 1.0
        global_mean = global_sum / global_count.clamp(min=1.0)  # []
        local_gradient_proxy = world_size * local_sum / global_count.clamp(min=1.0)  # []
        available = (global_count > 0).to(dtype=global_mean.dtype)  # []
        return available * (global_mean + local_gradient_proxy - local_gradient_proxy.detach())  # []

    def compute_local_correlation_loss(
        self,
        posteriors: Any,
        log: dict[str, torch.Tensor],
        split: str,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute SSVAE-style LCR on standardized posterior means.

        ``"first_frame_spatial"`` uses non-overlapping 2x2 windows on the first
        latent frame and paper-style 2x2x2 windows on later frames. ``"uniform"``
        instead forms 2x2x2 windows starting at the first frame, while retaining
        spatial-only supervision for single-frame inputs.
        ``"uniform_with_first_frame_spatial"`` uses the same uniform temporal
        pairs and additionally retains first-frame spatial windows. When any
        layout has an unmatched final frame, ``"overlap"`` adds a final
        two-frame window. Incomplete spatial edge windows are excluded.
        """
        latent_values, coords = self._posterior_mean_and_coords_for_lcr(posteriors)  # [N,C], [N,D]
        if latent_values.shape[0] == 0:
            pearson_vectors = latent_values.to(dtype=torch.float32)  # [0,C]
        else:
            latent_values = latent_values.to(dtype=torch.float32)  # [N,C]
            channel_mean = latent_values.mean(dim=0, keepdim=True)  # [1,C]
            std_correction = 1 if latent_values.shape[0] > 1 else 0
            channel_std = latent_values.std(dim=0, correction=std_correction, keepdim=True)  # [1,C]
            standardized_values = (latent_values - channel_mean.detach()) / (
                channel_std.detach() + LCR_CHANNEL_STD_EPS
            )  # [N,C]
            channel_centered_values = standardized_values - standardized_values.mean(dim=1, keepdim=True)  # [N,C]
            vector_norms = channel_centered_values.norm(dim=1, keepdim=True)  # [N,1]
            pearson_vectors = channel_centered_values / (vector_norms + LCR_VECTOR_NORM_EPS)  # [N,C]

        if coords.shape[0] == 0:
            batch_inverse = coords.new_empty((0,), dtype=torch.long)  # [0]
            relative_time = coords.new_empty((0,), dtype=torch.long)  # [0]
            relative_height = coords.new_empty((0,), dtype=torch.long)  # [0]
            relative_width = coords.new_empty((0,), dtype=torch.long)  # [0]
            sample_frame_counts = coords.new_empty((0,), dtype=torch.long)  # [0]
            complete_spatial_mask = coords.new_empty((0,), dtype=torch.bool)  # [0]
        else:
            batch_coords = coords[:, 0]  # [N]
            time_coords = coords[:, 1]  # [N]
            height_coords = coords[:, 2]  # [N]
            width_coords = coords[:, 3]  # [N]
            _unique_batch_coords, batch_inverse = torch.unique(
                batch_coords,
                sorted=True,
                return_inverse=True,
            )  # [B], [N]
            num_samples = int(_unique_batch_coords.shape[0])
            coordinate_max = torch.iinfo(coords.dtype).max
            coordinate_min = torch.iinfo(coords.dtype).min
            sample_time_min = coords.new_full((num_samples,), coordinate_max)  # [B]
            sample_time_min.scatter_reduce_(0, batch_inverse, time_coords, reduce="amin", include_self=True)  # [B]
            sample_time_max = coords.new_full((num_samples,), coordinate_min)  # [B]
            sample_time_max.scatter_reduce_(0, batch_inverse, time_coords, reduce="amax", include_self=True)  # [B]
            sample_height_min = coords.new_full((num_samples,), coordinate_max)  # [B]
            sample_height_min.scatter_reduce_(
                0,
                batch_inverse,
                height_coords,
                reduce="amin",
                include_self=True,
            )  # [B]
            sample_height_max = coords.new_full((num_samples,), coordinate_min)  # [B]
            sample_height_max.scatter_reduce_(
                0,
                batch_inverse,
                height_coords,
                reduce="amax",
                include_self=True,
            )  # [B]
            sample_width_min = coords.new_full((num_samples,), coordinate_max)  # [B]
            sample_width_min.scatter_reduce_(0, batch_inverse, width_coords, reduce="amin", include_self=True)  # [B]
            sample_width_max = coords.new_full((num_samples,), coordinate_min)  # [B]
            sample_width_max.scatter_reduce_(0, batch_inverse, width_coords, reduce="amax", include_self=True)  # [B]

            relative_time = time_coords - sample_time_min.index_select(0, batch_inverse)  # [N]
            relative_height = height_coords - sample_height_min.index_select(0, batch_inverse)  # [N]
            relative_width = width_coords - sample_width_min.index_select(0, batch_inverse)  # [N]
            sample_frame_counts = sample_time_max - sample_time_min + 1  # [B]
            sample_heights = sample_height_max - sample_height_min + 1  # [B]
            sample_widths = sample_width_max - sample_width_min + 1  # [B]
            complete_heights = 2 * torch.div(sample_heights, 2, rounding_mode="floor")  # [B]
            complete_widths = 2 * torch.div(sample_widths, 2, rounding_mode="floor")  # [B]
            complete_spatial_mask = (relative_height < complete_heights.index_select(0, batch_inverse)) & (
                relative_width < complete_widths.index_select(0, batch_inverse)
            )  # [N]

        coordinate_suffix = coords[:, 4:]  # [N,D-4]
        token_frame_counts = sample_frame_counts.index_select(0, batch_inverse)  # [N]
        if self.lcr_loss_temporal_layout == "first_frame_spatial":
            temporal_start = torch.ones_like(token_frame_counts)  # [N]
            spatial_only_mask = complete_spatial_mask & (relative_time == 0)  # [N]
        elif self.lcr_loss_temporal_layout == "uniform":
            temporal_start = torch.zeros_like(token_frame_counts)  # [N]
            spatial_only_mask = complete_spatial_mask & (relative_time == 0) & (token_frame_counts == 1)  # [N]
        else:
            temporal_start = torch.zeros_like(token_frame_counts)  # [N]
            spatial_only_mask = complete_spatial_mask & (relative_time == 0)  # [N]
        spatial_only_group_coords = torch.cat(
            [
                batch_inverse[spatial_only_mask, None],
                torch.div(relative_height[spatial_only_mask, None], 2, rounding_mode="floor"),
                torch.div(relative_width[spatial_only_mask, None], 2, rounding_mode="floor"),
                coordinate_suffix[spatial_only_mask],
            ],
            dim=1,
        )  # [Ns,Dg]
        image_parts = self._complete_window_correlation_parts(
            pearson_vectors[spatial_only_mask],
            spatial_only_group_coords,
            expected_tokens_per_window=4,
        )

        available_temporal_frames = token_frame_counts - temporal_start  # [N]
        complete_temporal_frames = 2 * torch.div(available_temporal_frames, 2, rounding_mode="floor")  # [N]
        temporal_stop = temporal_start + complete_temporal_frames  # [N]
        core_temporal_mask = (
            complete_spatial_mask & (relative_time >= temporal_start) & (relative_time < temporal_stop)
        )  # [N]
        core_temporal_group_coords = torch.cat(
            [
                batch_inverse[core_temporal_mask, None],
                torch.div(
                    relative_time[core_temporal_mask, None] - temporal_start[core_temporal_mask, None],
                    2,
                    rounding_mode="floor",
                ),
                torch.div(relative_height[core_temporal_mask, None], 2, rounding_mode="floor"),
                torch.div(relative_width[core_temporal_mask, None], 2, rounding_mode="floor"),
                coordinate_suffix[core_temporal_mask],
            ],
            dim=1,
        )  # [Nt,Dg]
        core_video_parts = self._complete_window_correlation_parts(
            pearson_vectors[core_temporal_mask],
            core_temporal_group_coords,
            expected_tokens_per_window=8,
        )

        has_unmatched_tail = (token_frame_counts > 1) & (available_temporal_frames.remainder(2) == 1)  # [N]
        if self.lcr_loss_temporal_tail_mode == "overlap":
            fallback_temporal_mask = (
                complete_spatial_mask & has_unmatched_tail & (relative_time >= token_frame_counts - 2)
            )  # [N]
        else:
            fallback_temporal_mask = torch.zeros_like(complete_spatial_mask)  # [N]
        fallback_temporal_group_coords = torch.cat(
            [
                batch_inverse[fallback_temporal_mask, None],
                torch.div(token_frame_counts[fallback_temporal_mask, None], 2, rounding_mode="floor"),
                torch.div(relative_height[fallback_temporal_mask, None], 2, rounding_mode="floor"),
                torch.div(relative_width[fallback_temporal_mask, None], 2, rounding_mode="floor"),
                coordinate_suffix[fallback_temporal_mask],
            ],
            dim=1,
        )  # [Nf,Dg]
        fallback_video_parts = self._complete_window_correlation_parts(
            pearson_vectors[fallback_temporal_mask],
            fallback_temporal_group_coords,
            expected_tokens_per_window=8,
        )

        local_stats = torch.stack(
            [
                image_parts.correlation_sum.detach(),
                image_parts.window_count,
                core_video_parts.correlation_sum.detach(),
                core_video_parts.window_count,
                fallback_video_parts.correlation_sum.detach(),
                fallback_video_parts.window_count,
            ]
        )  # [6]
        global_stats = local_stats.clone()  # [6]
        if dist.is_initialized():
            dist.all_reduce(global_stats)
        (
            global_image_sum,
            global_image_count,
            global_core_sum,
            global_core_count,
            global_fallback_sum,
            global_fallback_count,
        ) = global_stats.unbind()  # six [] tensors
        local_video_sum = core_video_parts.correlation_sum + fallback_video_parts.correlation_sum  # []
        global_video_sum = global_core_sum + global_fallback_sum  # []
        global_video_count = global_core_count + global_fallback_count  # []
        image_correlation = self._distributed_lcr_correlation_mean(
            image_parts.correlation_sum,
            global_image_sum,
            global_image_count,
        )  # []
        video_correlation = self._distributed_lcr_correlation_mean(
            local_video_sum,
            global_video_sum,
            global_video_count,
        )  # []
        image_available = (global_image_count > 0).to(dtype=torch.float32)  # []
        video_available = (global_video_count > 0).to(dtype=torch.float32)  # []
        component_count = image_available + video_available  # []
        average_correlation = (image_available * image_correlation + video_available * video_correlation) / (
            component_count.clamp(min=1.0)
        )  # []
        lcr_loss = F.relu(self.lcr_loss_threshold - average_correlation) * (component_count > 0).to(
            dtype=torch.float32
        )  # []
        global_fallback_fraction = global_fallback_count / global_video_count.clamp(min=1.0)  # []

        log[f"{split}/image_localcorr"] = image_correlation.detach()  # []
        log[f"{split}/video_localcorr"] = video_correlation.detach()  # []
        log[f"{split}/avg_localcorr"] = average_correlation.detach()  # []
        log[f"{split}/lcr_loss"] = lcr_loss.detach()  # []
        log[f"{split}/lcr_image_window_count"] = image_parts.window_count.detach()  # []
        log[f"{split}/lcr_video_window_count"] = (
            core_video_parts.window_count + fallback_video_parts.window_count
        ).detach()  # []
        log[f"{split}/lcr_temporal_fallback_window_fraction"] = global_fallback_fraction.detach()  # []
        return lcr_loss, log

    @staticmethod
    def _outlier_group_count(posteriors: Any) -> int:
        """Return the local number of latent groups used by outlier normalization."""
        latent_mean = posteriors.mean
        raw_parameters = getattr(posteriors, "raw_parameters", None)
        if raw_parameters is not None and getattr(raw_parameters, "coords", None) is not None:
            coords = raw_parameters.coords.to(device=latent_mean.device)  # [N,D]
            valid_coords = coords[(coords >= 0).all(dim=1)]  # [Nv,D]
            if valid_coords.shape[0] == 0:
                return 0
            group_coords = valid_coords[:, :2].to(dtype=torch.long)  # [Nv,2]
            return int(torch.unique(group_coords, dim=0).shape[0])
        if latent_mean.ndim == 5:
            return int(latent_mean.shape[0] * latent_mean.shape[2])
        if latent_mean.ndim == 4:
            return int(latent_mean.shape[0])
        if latent_mean.ndim == 2:
            return 1
        raise ValueError(f"Unsupported posterior mean shape for outlier loss: {tuple(latent_mean.shape)}")

    def _compute_grouped_outlier_penalty_loss(
        self,
        latent_values: torch.Tensor,
        inverse_indices: torch.Tensor,
        num_groups: int,
        global_group_count: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute paper-aligned latent OPL over already-grouped latent tokens."""
        if latent_values.numel() == 0 or num_groups == 0:
            latent_values = latent_values.to(torch.float32)  # [0,C]
            group_losses = latent_values.new_empty((0,), dtype=torch.float32)  # [0]
            token_margins = latent_values.new_empty((0,), dtype=torch.float32)  # [0]
            outlier_fraction = latent_values.new_empty((0,), dtype=torch.float32)  # [0]
        else:
            latent_values = latent_values.to(torch.float32)  # [N,C]
            inverse_indices = inverse_indices.to(device=latent_values.device, dtype=torch.long)  # [N]
            num_channels = latent_values.shape[1]
            scatter_indices = inverse_indices[:, None].expand(-1, num_channels)  # [N,C]
            group_sums = latent_values.new_zeros((num_groups, num_channels))  # [G,C]
            group_sums.scatter_add_(0, scatter_indices, latent_values)  # [G,C]
            group_counts = torch.bincount(inverse_indices, minlength=num_groups).to(
                device=latent_values.device,
                dtype=torch.float32,
            )  # [G]
            group_counts_clamped = group_counts.clamp(min=1.0)  # [G]
            group_means = group_sums / group_counts_clamped[:, None]  # [G,C]
            centered_values = latent_values - group_means.index_select(0, inverse_indices)  # [N,C]
            squared_centered_values = centered_values.pow(2)  # [N,C]
            group_square_sums = latent_values.new_zeros((num_groups, num_channels))  # [G,C]
            group_square_sums.scatter_add_(0, scatter_indices, squared_centered_values)  # [G,C]
            group_variances = group_square_sums / group_counts_clamped[:, None]  # [G,C]
            group_variance_sums = group_variances.sum(dim=1)  # [G]
            group_thresholds = self.outlier_loss_threshold * self._safe_sqrt_norm(group_variance_sums)  # [G]
            centered_square_sums = squared_centered_values.sum(dim=1)  # [N]
            token_norms = self._safe_sqrt_norm(centered_square_sums)  # [N]
            token_thresholds = group_thresholds.index_select(0, inverse_indices)  # [N]
            token_margins = token_norms - token_thresholds  # [N]
            token_penalties = token_margins.clamp_min(0.0)  # [N]
            group_penalty_sums = latent_values.new_zeros((num_groups,))  # [G]
            group_penalty_sums.scatter_add_(0, inverse_indices, token_penalties)  # [G]
            group_losses = group_penalty_sums / group_counts_clamped  # [G]
            outlier_fraction = (token_penalties > 0).to(torch.float32)  # [N]

        outlier_loss = self._distributed_mean_over_tensor_elements_or_zero(
            group_losses,
            global_count=global_group_count,
        )  # []
        outlier_log = {
            "outlier_loss": self._distributed_global_mean_for_logging_or_zero(
                group_losses,
                reduce_across_ranks=self.globally_reduce_loss_metrics,
            ),  # []
            "outlier_group_count": group_losses.new_tensor(float(group_losses.numel())),  # []
            "latent_outlier_margin_max": self._distributed_global_extreme_for_logging_or_zero(
                token_margins,
                dist.ReduceOp.MAX,
                reduce_across_ranks=self.globally_reduce_loss_metrics,
            ),  # []
            "latent_outlier_fraction": self._distributed_global_mean_for_logging_or_zero(
                outlier_fraction,
                reduce_across_ranks=self.globally_reduce_loss_metrics,
            ),  # []
            "outlier_token_count": outlier_fraction.new_tensor(float(outlier_fraction.numel())),  # []
        }
        return outlier_loss, outlier_log

    def compute_outlier_penalty_loss(
        self,
        posteriors: Any,
        log: dict[str, torch.Tensor],
        split: str,
        global_group_count: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute MovieGen-style OPL on posterior means.

        Sparse UniAE latents are grouped by ``(batch, latent_t)`` so each
        latent frame is regularized independently, matching MovieGen's
        instruction to roll video time into the batch dimension.
        """
        latent_mean = posteriors.mean.float()  # [N,C] or dense channels-first latent
        raw_parameters = getattr(posteriors, "raw_parameters", None)
        if raw_parameters is not None and getattr(raw_parameters, "coords", None) is not None:
            coords = raw_parameters.coords.to(device=latent_mean.device)  # [N,D]
            valid_mask = (coords >= 0).all(dim=1)  # [N]
            latent_values = latent_mean[valid_mask]  # [Nv,C]
            valid_coords = coords[valid_mask]  # [Nv,D]
            group_coords = valid_coords[:, :2].to(dtype=torch.long)  # [Nv,2]
            _unique_group_coords, inverse_indices = torch.unique(
                group_coords,
                dim=0,
                return_inverse=True,
            )  # [G,2], [Nv]
            num_groups = int(_unique_group_coords.shape[0])
        else:
            if latent_mean.ndim == 5:
                batch_size, num_channels, num_frames, height, width = (int(dim) for dim in latent_mean.shape)
                num_groups = batch_size * num_frames
                latent_grouped = latent_mean.permute(0, 2, 3, 4, 1).reshape(
                    num_groups,
                    height * width,
                    num_channels,
                )  # [G,S,C]
                latent_values = latent_grouped.flatten(0, 1)  # [N,C]
                inverse_indices = torch.arange(num_groups, device=latent_mean.device).repeat_interleave(
                    height * width
                )  # [N]
            elif latent_mean.ndim == 4:
                batch_size, num_channels, height, width = (int(dim) for dim in latent_mean.shape)
                num_groups = batch_size
                latent_grouped = latent_mean.permute(0, 2, 3, 1).reshape(
                    num_groups,
                    height * width,
                    num_channels,
                )  # [G,S,C]
                latent_values = latent_grouped.flatten(0, 1)  # [N,C]
                inverse_indices = torch.arange(num_groups, device=latent_mean.device).repeat_interleave(
                    height * width
                )  # [N]
            elif latent_mean.ndim == 2:
                latent_values = latent_mean  # [N,C]
                num_groups = 1
                inverse_indices = torch.zeros(latent_mean.shape[0], device=latent_mean.device, dtype=torch.long)  # [N]
            else:
                raise ValueError(f"Unsupported posterior mean shape for outlier loss: {tuple(latent_mean.shape)}")

        outlier_loss, outlier_log = self._compute_grouped_outlier_penalty_loss(
            latent_values=latent_values,
            inverse_indices=inverse_indices,
            num_groups=num_groups,
            global_group_count=global_group_count,
        )
        for key, value in outlier_log.items():
            log[f"{split}/{key}"] = value
        return outlier_loss, log

    def compute_reg_loss(
        self,
        posteriors: Any,
        log: dict[str, torch.Tensor],
        split: str,
        task_weight: float = 1.0,
        kl_values: torch.Tensor | None = None,
        global_kl_count: torch.Tensor | None = None,
        global_outlier_group_count: torch.Tensor | None = None,
        reconstruction_loss: torch.Tensor | None = None,
        encoder_last_layer: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute regularization (KL divergence) loss.

        Args:
            posteriors: Posterior distribution object with kl() method.
            log: Dictionary for logging metrics.
            split: Split name for logging.
            task_weight: Additional task-specific multiplier applied to KL loss.
            kl_values: Optional cached local KL values.
            global_kl_count: Optional pre-reduced KL element count.
            global_outlier_group_count: Optional pre-reduced outlier group count.
            reconstruction_loss: Reconstruction objective used to balance
                adaptive LCR gradients.
            encoder_last_layer: Encoder output parameter used for adaptive LCR
                gradient-norm measurement.

        Returns:
            Tuple of (regularization loss, updated log dict).
        """
        kl_values = posteriors.kl().float() if kl_values is None else kl_values  # [N] or [...]
        kl_loss = self._distributed_mean_over_tensor_elements(
            kl_values,
            global_count=global_kl_count,
        )  # []
        logvar_values = posteriors.logvar.float()  # [...]
        log[f"{split}/kl_loss"] = self._distributed_global_mean_for_logging(
            kl_values,
            reduce_across_ranks=self.globally_reduce_loss_metrics,
        )  # []
        log[f"{split}/logvar"] = self._distributed_global_mean_for_logging(
            logvar_values,
            reduce_across_ranks=self.globally_reduce_loss_metrics,
        )  # []
        log[f"{split}/logvar_max"] = self._distributed_global_extreme_for_logging(
            logvar_values.max(),
            dist.ReduceOp.MAX,
            reduce_across_ranks=self.globally_reduce_loss_metrics,
        )  # []
        log[f"{split}/logvar_min"] = self._distributed_global_extreme_for_logging(
            logvar_values.min(),
            dist.ReduceOp.MIN,
            reduce_across_ranks=self.globally_reduce_loss_metrics,
        )  # []
        loss = (self.gen_weight * task_weight * self.kl_weight * kl_loss).to(torch.float32)  # []

        if self.outlier_loss_weight > 0 or self.outlier_loss_log_only:
            outlier_loss, log = self.compute_outlier_penalty_loss(
                posteriors=posteriors,
                log=log,
                split=split,
                global_group_count=global_outlier_group_count,
            )
            if not self.outlier_loss_log_only:
                loss = loss + (self.gen_weight * self.outlier_loss_weight * outlier_loss).to(torch.float32)  # []

        if self.lcr_loss_weight > 0 or self.lcr_loss_log_only:
            lcr_loss, log = self.compute_local_correlation_loss(
                posteriors=posteriors,
                log=log,
                split=split,
            )
            effective_lcr_weight: float | torch.Tensor = self.lcr_loss_weight
            if self.lcr_loss_adaptive_weight:
                if reconstruction_loss is None or encoder_last_layer is None:
                    raise ValueError("Adaptive LCR weighting requires reconstruction_loss and encoder_last_layer.")
                if not encoder_last_layer.requires_grad:
                    raise ValueError("Adaptive LCR weighting requires a trainable encoder_last_layer.")
                if lcr_loss.requires_grad:
                    # Keep autograd's fail-closed ``allow_unused=False`` contract. A disconnected
                    # projection is a model-wiring error, while legitimate zero-window batches
                    # take the explicit zero-weight branch below.
                    reconstruction_grads = torch.autograd.grad(
                        reconstruction_loss,
                        encoder_last_layer,
                        retain_graph=True,
                    )[0]  # same shape as encoder_last_layer
                    lcr_grads = torch.autograd.grad(
                        lcr_loss,
                        encoder_last_layer,
                        retain_graph=True,
                    )[0]  # same shape as encoder_last_layer
                    reconstruction_grad_norm = reconstruction_grads.norm()  # []
                    lcr_grad_norm = lcr_grads.norm()  # []
                    adaptive_ratio_unclipped = (reconstruction_grad_norm / (lcr_grad_norm + 1.0e-4)).detach()  # []
                    adaptive_ratio = adaptive_ratio_unclipped.clamp(0.0, self.lcr_loss_adaptive_max)  # []
                    adaptive_ratio_clip_fraction = (adaptive_ratio_unclipped > self.lcr_loss_adaptive_max).to(
                        dtype=reconstruction_loss.dtype
                    )  # []
                else:
                    reconstruction_grad_norm = reconstruction_loss.new_zeros(())  # []
                    lcr_grad_norm = reconstruction_loss.new_zeros(())  # []
                    adaptive_ratio_unclipped = reconstruction_loss.new_zeros(())  # []
                    adaptive_ratio = reconstruction_loss.new_zeros(())  # []
                    adaptive_ratio_clip_fraction = reconstruction_loss.new_zeros(())  # []
                effective_lcr_weight = self.lcr_loss_adaptive_multiplier * self.lcr_loss_weight * adaptive_ratio  # []
                log[f"{split}/lcr_reconstruction_grad_norm"] = reconstruction_grad_norm.detach()  # []
                log[f"{split}/lcr_grad_norm"] = lcr_grad_norm.detach()  # []
                log[f"{split}/lcr_adaptive_ratio_unclipped"] = adaptive_ratio_unclipped  # []
                log[f"{split}/lcr_adaptive_ratio"] = adaptive_ratio  # []
                log[f"{split}/lcr_adaptive_ratio_clip_fraction"] = adaptive_ratio_clip_fraction  # []
            weighted_lcr_loss = self.gen_weight * effective_lcr_weight * lcr_loss  # []
            if isinstance(effective_lcr_weight, torch.Tensor):
                effective_lcr_weight_log = effective_lcr_weight.detach()  # []
            else:
                effective_lcr_weight_log = lcr_loss.new_tensor(effective_lcr_weight)  # []
            log[f"{split}/lcr_effective_weight"] = effective_lcr_weight_log
            log[f"{split}/weighted_lcr_loss"] = weighted_lcr_loss.detach()  # []
            if not self.lcr_loss_log_only:
                loss = loss + weighted_lcr_loss.to(torch.float32)  # []

        return loss, log

    def forward(
        self,
        img_list: list[torch.Tensor],
        rec_list: list[torch.Tensor],
        img_resize: list[torch.Tensor],
        rec_resize: list[torch.Tensor],
        posteriors: Any,
        image_feat: torch.Tensor | None = None,
        post_image_feat: torch.Tensor | None = None,
        teacher_image_feat: torch.Tensor | None = None,
        text_feat: torch.Tensor | None = None,
        commit_loss: torch.Tensor | None = None,
        quant_indices: torch.Tensor | None = None,
        codebook_size: int = 65536,
        task_type: str = "image_rec",
        optimizer_idx: int = 0,
        global_step: int = 0,
        split: str = "train",
        logit_scale: torch.Tensor | None = None,
        logit_bias: torch.Tensor | None = None,
        teacher_logit_scale: torch.Tensor | None = None,
        teacher_logit_bias: torch.Tensor | None = None,
        post_logit_scale: torch.Tensor | None = None,
        post_logit_bias: torch.Tensor | None = None,
        accelerator: Any | None = None,
        text_logits: torch.Tensor | None = None,
        text_hidden_states: torch.Tensor | None = None,
        text_output_projection: nn.Module | None = None,
        text_targets: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        encoder_last_layer: torch.Tensor | None = None,
        commitment_token_count: int | None = None,
        itg_distributed_normalizer: PrefetchedDistributedNormalizer | None = None,
        reconstruction_distributed_normalizer: PrefetchedDistributedNormalizer | None = None,
        commitment_distributed_normalizer: PrefetchedDistributedNormalizer | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute total loss.

        Args:
            img_list: List of original images.
            rec_list: List of reconstructed images.
            img_resize: List of resized original images for perceptual loss.
            rec_resize: List of resized reconstructed images for perceptual loss.
            posteriors: Posterior distribution for KL loss.
            image_feat: Image features for ITC/ITD loss.
            post_image_feat: Post-encoder image features.
            teacher_image_feat: Teacher model image features.
            text_feat: Text features for ITC/ITD loss.
            commit_loss: Commitment loss from quantizer.
            quant_indices: Quantizer code indices for codebook usage stats.
            codebook_size: Size of the codebook for usage computation.
            task_type: Type of task (e.g., "image_rec", "video_rec").
            optimizer_idx: Optimizer index (0 for generator, 1 for discriminator).
            global_step: Current training step.
            split: Split name for logging ("train" or "val").
            logit_scale: Scale for logits in contrastive loss.
            logit_bias: Bias for logits in contrastive loss.
            teacher_logit_scale: Teacher model logit scale.
            teacher_logit_bias: Teacher model logit bias.
            post_logit_scale: Post-encoder logit scale.
            post_logit_bias: Post-encoder logit bias.
            accelerator: Accelerator for distributed training.
            text_logits: Dense sequence logits.
            text_hidden_states: Dense decoder states projected to vocabulary in
                bounded chunks when ``itg_loss_chunk_size`` is configured.
            text_output_projection: LM head used with ``text_hidden_states``.
            segment_ids: Packed-sequence segment IDs for masking cross-segment
                next-token targets in ITG loss.
            encoder_last_layer: Encoder output parameter used only for optional
                adaptive LCR gradient balancing.
            commitment_token_count: Number of local tokens included in an RQ
                commitment-loss mean.
            itg_distributed_normalizer: Optional exact ITG statistics being
                reduced on CPU while decoder compute runs.
            reconstruction_distributed_normalizer: Optional exact reconstruction
                counts being reduced on CPU while decoder compute runs.
            commitment_distributed_normalizer: Optional exact global RQ token
                count being reduced on CPU while tokenizer compute runs.
            **kwargs: Additional arguments.

        Returns:
            Tuple of (total loss tensor, log dictionary).
        """
        log = {}
        # Normalize task_type for logging:
        # video_rec_p16t4_w, video_rec_p16t4_d -> video_rec_p16t4
        normalized_task_type = task_type
        if task_type.startswith("video_rec_p16t4"):
            normalized_task_type = "video_rec_p16t4"
        split = split + "-" + normalized_task_type

        # Get device
        device = accelerator.device if accelerator is not None else self.dummy_param.device
        loss = torch.tensor(0.0, device=device)

        if optimizer_idx == 1:
            if self.use_disc_loss:
                raise NotImplementedError("Discriminator loss path is not implemented in LPIPSWithDiscriminator.")
            return loss, log

        # Determine if we should compute reconstruction loss
        use_rec_loss = False
        if self.use_rec_loss and rec_resize is not None and rec_list is not None:
            use_rec_loss = True
            if self.disentangle_itc_rec and image_feat is not None and text_feat is not None:
                use_rec_loss = False

        # Determine if we should compute regularization loss.
        use_reg_loss = False
        if self.use_reg_loss and rec_resize is not None and rec_list is not None:
            use_reg_loss = True
            if self.disentangle_itc_rec and image_feat is not None and text_feat is not None:
                use_reg_loss = False

        cached_kl_values: torch.Tensor | None = None
        reconstruction_objective: torch.Tensor | None = None
        global_rec_sample_count: torch.Tensor | None = None
        global_kl_count: torch.Tensor | None = None
        global_outlier_group_count: torch.Tensor | None = None
        if reconstruction_distributed_normalizer is not None:
            global_counts = reconstruction_distributed_normalizer.wait()  # [3]
            global_rec_sample_count = global_counts[0]
            global_kl_count = global_counts[1]
            global_outlier_group_count = global_counts[2]
        elif self.pack_reconstruction_normalization_reductions and (use_rec_loss or use_reg_loss):
            local_counts: list[torch.Tensor] = []
            count_names: list[str] = []
            if use_rec_loss:
                local_counts.append(torch.tensor(float(len(img_list)), device=device, dtype=torch.float32))
                count_names.append("reconstruction")
            if use_reg_loss:
                cached_kl_values = posteriors.kl().float()  # [N] or [...]
                local_counts.append(torch.tensor(float(cached_kl_values.numel()), device=device, dtype=torch.float32))
                count_names.append("kl")
                if self.outlier_loss_weight > 0 or self.outlier_loss_log_only:
                    local_counts.append(
                        torch.tensor(float(self._outlier_group_count(posteriors)), device=device, dtype=torch.float32)
                    )
                    count_names.append("outlier")

            packed_counts = torch.stack(local_counts)  # [K]
            if dist.is_initialized():
                dist.all_reduce(packed_counts)
            global_counts = dict(zip(count_names, packed_counts.unbind(), strict=True))
            global_rec_sample_count = global_counts.get("reconstruction")
            global_kl_count = global_counts.get("kl")
            global_outlier_group_count = global_counts.get("outlier")

        # Compute reconstruction loss
        if use_rec_loss:
            task_rec_weight = self._reconstruction_task_weight(task_type)
            rec_loss, weighted_rec_loss = self.compute_reconstruction_loss(
                img_list,
                rec_list,
                img_resize,
                rec_resize,
                log,
                split,
                global_sample_count=global_rec_sample_count,
            )
            loss += self.gen_weight * task_rec_weight * rec_loss
            reconstruction_objective = task_rec_weight * rec_loss  # []

        # Compute regularization (KL) loss
        if use_reg_loss:
            reg_loss, log = self.compute_reg_loss(
                posteriors=posteriors,
                log=log,
                split=split,
                task_weight=self._reconstruction_task_weight(task_type),
                kl_values=cached_kl_values,
                global_kl_count=global_kl_count,
                global_outlier_group_count=global_outlier_group_count,
                reconstruction_loss=reconstruction_objective,
                encoder_last_layer=encoder_last_layer,
            )
            loss += reg_loss

        # Add commitment loss from quantizer
        if commit_loss is not None:
            normalized_commit_loss = commit_loss
            if commitment_distributed_normalizer is not None and commitment_token_count is None:
                raise ValueError("A commitment-loss distributed normalizer requires commitment_token_count.")
            if commitment_token_count is not None:
                normalized_commit_loss = self._normalize_commitment_loss(
                    commit_loss,
                    commitment_token_count,
                    commitment_distributed_normalizer,
                )
            loss += self.discrete_weight * normalized_commit_loss
            # MetricsLoggingCallback already weights this local mean by sparse-token
            # count, so retain the unscaled value for correct global reporting.
            log[f"{split}/commit_loss"] = commit_loss.detach().mean()  # []

        # Compute codebook coverage statistics
        if quant_indices is not None:
            from cosmos_framework.evaluation.tokenizer.visual.metric import compute_codebook_usage

            codebook_stats = compute_codebook_usage(quant_indices, codebook_size)
            log[f"{split}/codebook_usage"] = codebook_stats["active_ratio"]
            log[f"{split}/codebook_perplexity"] = codebook_stats["perplexity"]
            log[f"{split}/active_codes"] = codebook_stats["active_codes"]

        # Image-text contrastive loss
        use_itc_loss = False
        if (
            self.use_itc_loss
            and image_feat is not None
            and text_feat is not None
            and task_type_is(split, TaskFamily.IMAGE_TEXT)
        ):
            use_itc_loss = True

        if use_itc_loss and self.image_text_loss is not None:
            itc_loss = self.image_text_loss(
                image_feat,
                text_feat,
                logit_scale,
                logit_bias,
                accelerator=accelerator,
            )
            log[f"{split}/itc_loss"] = itc_loss.detach().mean()
            loss += self.itc_weight * itc_loss.mean()

        # Image-text distillation loss
        use_itd_loss = False
        if (
            self.use_itd_loss
            and image_feat is not None
            and text_feat is not None
            and teacher_image_feat is not None
            and task_type_is(split, TaskFamily.IMAGE_TEXT)
        ):
            use_itd_loss = True

        if use_itd_loss and self.itd_loss is not None:
            itd_loss = self.itd_loss(
                image_feat,
                text_feat,
                logit_scale,
                logit_bias,
                teacher_image_feat,
                teacher_logit_scale,
                teacher_logit_bias,
                accelerator=accelerator,
            )
            log[f"{split}/itd_loss"] = itd_loss.detach().mean()
            loss += self.itd_weight * itd_loss.mean()

        # Post-encoder ITD loss
        use_post_itd_loss = False
        if (
            self.use_post_itd_loss
            and post_image_feat is not None
            and text_feat is not None
            and teacher_image_feat is not None
            and task_type_is(split, TaskFamily.IMAGE_TEXT)
        ):
            use_post_itd_loss = True

        if use_post_itd_loss and self.itd_loss is not None:
            post_itd_loss = self.itd_loss(
                post_image_feat,
                text_feat,
                post_logit_scale,
                post_logit_bias,
                teacher_image_feat,
                teacher_logit_scale,
                teacher_logit_bias,
                accelerator=accelerator,
            )
            log[f"{split}/post_itd_loss"] = post_itd_loss.detach().mean()
            loss += self.post_itd_weight * post_itd_loss.mean()

        # Image-to-text generation loss (configured causal-LM text decoder).
        # Use Megatron-style global denominator normalization. This yields the
        # configured global average after DDP gradient averaging, even when
        # valid token or weighted-sample counts differ across ranks.
        has_chunked_text_output = text_hidden_states is not None or text_output_projection is not None
        if has_chunked_text_output and (text_hidden_states is None or text_output_projection is None):
            raise ValueError("text_hidden_states and text_output_projection must be provided together.")
        if text_logits is not None and has_chunked_text_output:
            raise ValueError("Provide either text_logits or text_hidden_states, not both.")
        if (
            self.use_itg_loss
            and self.itg_loss_fn is not None
            and (text_logits is not None or has_chunked_text_output)
            and text_targets is not None
        ):
            # Shift for next-token prediction (standard HuggingFace causal LM convention).
            shift_targets = text_targets[..., 1:].contiguous()  # [B,T]
            if segment_ids is not None:
                same_segment = (segment_ids[..., 1:] >= 0) & (segment_ids[..., :-1] >= 0)  # [B,T]
                same_segment &= segment_ids[..., 1:] == segment_ids[..., :-1]  # [B,T]
                shift_targets = shift_targets.masked_fill(~same_segment, -100)  # [B,T]
            flat_targets = shift_targets.reshape(-1).long()  # [B*T]
            valid_mask = flat_targets != -100  # [B*T]
            num_valid_local = valid_mask.sum().detach().float()  # []

            flat_logits = None
            flat_token_losses = None
            correct_count = None
            if text_hidden_states is not None and text_output_projection is not None:
                if text_hidden_states.shape[:2] != text_targets.shape:
                    raise ValueError(
                        "Text hidden-state/target shape mismatch: "
                        f"got {tuple(text_hidden_states.shape[:2])} and {tuple(text_targets.shape)}."
                    )
                shift_hidden_states = text_hidden_states[..., :-1, :].contiguous()  # [B,T,D]
                flat_hidden_states = shift_hidden_states.reshape(-1, shift_hidden_states.shape[-1])  # [B*T,D]
                flat_token_losses, correct_count = self._compute_itg_token_losses_from_hidden_states(
                    flat_hidden_states=flat_hidden_states,
                    flat_targets=flat_targets,
                    output_projection=text_output_projection,
                )
                metric_reference = flat_hidden_states
            else:
                assert text_logits is not None
                shift_logits = text_logits[..., :-1, :].contiguous()  # [B,T,Vocab]
                flat_logits = shift_logits.reshape(-1, shift_logits.shape[-1])  # [B*T,Vocab]
                metric_reference = flat_logits

            prefetched_stats = itg_distributed_normalizer.wait() if itg_distributed_normalizer is not None else None
            world_size = dist.get_world_size() if dist.is_initialized() else 1

            if self.use_itg_weighted_ce:
                if flat_token_losses is not None:
                    token_losses = flat_token_losses.view_as(shift_targets)  # [B,T]
                    weighted_numerator, weighted_denominator, num_valid_samples, itg_loss_sum = (
                        self._compute_weighted_itg_loss_parts_from_token_losses(
                            token_losses=token_losses,
                            shift_targets=shift_targets,
                            segment_ids=segment_ids,
                        )
                    )
                else:
                    assert flat_logits is not None
                    shift_logits = flat_logits.view(*shift_targets.shape, flat_logits.shape[-1])  # [B,T,Vocab]
                    weighted_numerator, weighted_denominator, num_valid_samples, itg_loss_sum = (
                        self._compute_weighted_itg_loss_parts(
                            shift_logits=shift_logits,
                            shift_targets=shift_targets,
                            segment_ids=segment_ids,
                        )
                    )
                weighted_denominator_global = (
                    weighted_denominator.detach().clone() if prefetched_stats is None else prefetched_stats[1]
                )  # []
                num_valid_global = num_valid_local.clone() if prefetched_stats is None else prefetched_stats[0]
                num_valid_samples_global = (
                    num_valid_samples.detach().clone() if prefetched_stats is None else prefetched_stats[2]
                )  # []
                if prefetched_stats is None and dist.is_initialized():
                    if self.pack_itg_normalization_reductions and self.globally_reduce_loss_metrics:
                        packed_reduction = torch.stack(
                            [weighted_denominator_global, num_valid_global, num_valid_samples_global]
                        )  # [3]
                        dist.all_reduce(packed_reduction)
                        weighted_denominator_global = packed_reduction[0]  # []
                        num_valid_global = packed_reduction[1]  # []
                        num_valid_samples_global = packed_reduction[2]  # []
                    else:
                        dist.all_reduce(weighted_denominator_global)
                        if self.globally_reduce_loss_metrics:
                            dist.all_reduce(num_valid_global)
                            dist.all_reduce(num_valid_samples_global)
                valid_global_scale = (weighted_denominator_global > 0).to(dtype=weighted_numerator.dtype)  # []
                itg_loss = (
                    weighted_numerator
                    * (float(world_size) / weighted_denominator_global.clamp(min=1.0))
                    * valid_global_scale
                )  # []
                itg_loss_mean = (weighted_numerator.detach() / weighted_denominator.detach().clamp(min=1.0)) * (
                    weighted_denominator.detach() > 0
                ).to(dtype=weighted_numerator.dtype)  # []
                log[f"{split}/itg_weighted_ce_exponent"] = metric_reference.new_tensor(
                    self.itg_weighted_ce_exponent,
                    dtype=torch.float32,
                )  # []
                log[f"{split}/itg_num_valid_samples"] = num_valid_samples
                log[f"{split}/itg_weighted_denominator"] = weighted_denominator.detach()
                log[f"{split}/itg_token_loss"] = (itg_loss_sum / num_valid_local.clamp(min=1.0)).detach()
            else:
                num_valid_global = num_valid_local.clone() if prefetched_stats is None else prefetched_stats[0]
                if prefetched_stats is None and dist.is_initialized():
                    dist.all_reduce(num_valid_global)
                if flat_token_losses is not None:
                    itg_loss_sum = flat_token_losses.sum()  # []
                else:
                    assert flat_logits is not None
                    itg_loss_sum = self._compute_itg_loss_sum(flat_logits.float(), flat_targets)  # []
                valid_global_scale = (num_valid_global > 0).to(dtype=itg_loss_sum.dtype)  # []
                itg_loss = (  # []
                    itg_loss_sum * (float(world_size) / num_valid_global.clamp(min=1.0)) * valid_global_scale
                )
                itg_loss_mean = (itg_loss_sum / num_valid_local.clamp(min=1.0)).detach()  # []

            log[f"{split}/itg_loss"] = itg_loss_mean
            log[f"{split}/itg_perplexity"] = torch.exp(itg_loss_mean).clamp(max=1e4)
            log[f"{split}/itg_num_valid_tokens"] = num_valid_local
            if self.globally_reduce_loss_metrics:
                log[f"{split}/itg_num_valid_tokens_global"] = num_valid_global
                if self.use_itg_weighted_ce:
                    log[f"{split}/itg_num_valid_samples_global"] = num_valid_samples_global

            with torch.no_grad():
                if correct_count is None:
                    assert flat_logits is not None
                    preds = flat_logits.argmax(dim=-1)  # [B*T]
                    correct_count = ((preds == flat_targets) & valid_mask).float().sum()  # []
                correct = correct_count / num_valid_local.clamp(min=1.0)  # []
                log[f"{split}/itg_token_accuracy"] = correct

            loss += self.itg_weight * itg_loss

        log[f"{split}/total_loss"] = loss.clone().detach().mean()
        return loss, log
