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

"""Interactive causal pipeline configuration (the model.* surface of the causal Interactive model)."""

from __future__ import annotations

from typing import Any, Literal

import attrs

from cosmos_framework.configs.base.defaults.interactive_dmd2 import DMD2RFConfig
from cosmos_framework.configs.base.defaults.interactive_flex_attention import CausalFlexAttentionConfig
from cosmos_framework.configs.base.defaults.interactive_replay_attention import (
    TEACHER_FORCING_KV_IMPLEMENTATIONS,
    TeacherForcingKVImplementation,
    TeacherForcingReplayPolicyConfig,
)
from cosmos_framework.model.mot.causal.attention_io import AttentionIOLayout
from cosmos_framework.trainer.pipelines.mot.config import MoTPipelineConfig as OmniMoTModelConfig

# Framed-caption capacity chosen for long multi-caption rollouts with headroom; configurable for
# other datasets, and used only for static-compile padding, never media positions.
_DEFAULT_ROLLING_STATIC_CAPTION_MAX_TOKENS: int = 1024


@attrs.define(slots=False)
class OmniMoTCausalModelConfig(OmniMoTModelConfig):
    """Config for the causal (AR / teacher-forcing) extension of OmniMoTModel.

    Inherits all base-model fields and adds causal-specific settings for
    diffusion forcing, teacher forcing, and inference cache sizes.
    The remaining causal fields (``video_temporal_causal``,
    ``causal_training_strategy``) still live on the parent because the base
    class reads them directly; they will migrate here once the corresponding
    base-class logic moves behind overridable hooks.
    """

    # The base VFM config remains unchanged. This subclass adds replayed
    # teacher-forcing connectivity only for interactive causal models.
    flex_attention: CausalFlexAttentionConfig = CausalFlexAttentionConfig()

    # Select the replay implementation through one causal-model input instead
    # of reconstructing it from lower-level attention settings. The model
    # resolves this selector to the internal two-way Flex/maskless or three-way
    # attention layout while it builds the network.
    teacher_forcing_kv_implementation: TeacherForcingKVImplementation = attrs.field(
        default="singleview_threeway_kv",
        validator=attrs.validators.in_(TEACHER_FORCING_KV_IMPLEMENTATIONS),
    )

    # Backend-neutral connectivity for clean replay and transfer control. All
    # replay implementations consume the same policy object.
    teacher_forcing_replay_policy: TeacherForcingReplayPolicyConfig = attrs.Factory(TeacherForcingReplayPolicyConfig)

    # Tensor layout at the attention boundary when CP is enabled. Both layouts
    # may run the attention kernel with head-sharded Q/K/V:
    # ``sequence_sharded`` keeps surrounding projections/MLP sequence-sharded
    # with Ulysses-style all-to-all into/out of attention, while
    # ``replicated`` keeps current-frame hidden states replicated, slices
    # local heads before attention, then reduces/gathers attention output back
    # to replicated hidden states. The ``replicated`` layout is only tested for
    # interactive models.
    attention_io_layout: AttentionIOLayout = "sequence_sharded"

    # σ_small injected into clean-context frames at AR inference under
    # causal_training_strategy="diffusion_forcing". Under DF training, the per-frame
    # σ sampler has continuous support on (0, 1) and never emits exactly 0, so a
    # truly-clean (σ=0) context frame — the TF-style refresh path — is
    # out-of-distribution at inference. The K/V-seeding pass instead feeds
    # x_in = σ_small · ε + (1 - σ_small) · x to keep cache inputs inside the
    # training distribution. Interpreted as post-shift σ (the actual noise level the
    # model sees), so the timestep passed to the network is σ_small · num_train_timesteps
    # with no further shift-transform. Default is empirical — tune per model.
    # Ignored when causal_training_strategy != "diffusion_forcing".
    sigma_diffusion_forcing: float = 0.02

    # Rolling KV cache size for AR inference, specified in latent frames.
    # None = unbounded (keep all frames). When set, GenKVCache uses a circular
    # buffer of this many latent frames. For framewise
    # causal_control_with_rgb_history Transfer, this is the total logical
    # temporal window including the current frame; the physical cache contains
    # paired control/RGB entries.
    kv_cache_inference_size: int | None = None

    # Number of initial AR-inference generation frames to keep pinned in the
    # KV cache while later frames roll through the remaining cache slots. For
    # Transfer this is expressed in logical frames and pins both control and RGB.
    attention_sink_size: int = 0

    # Opt-in multiview replay inference cache. Count completed synchronized
    # chunks, including the pinned sink, separately from the live current chunk.
    # None preserves the existing RGB fixed-slot and joint prefix-replay paths.
    rolling_kv_cache_chunks: int | None = None
    rolling_kv_sink_chunks: int = 1
    # Segmented prompting keeps an optional initial text prefix and exposes the current caption
    # segment plus configured neighbors at each media timestamp. Inference only.
    rolling_prompt_policy: Literal["segmented"] | None = None
    rolling_text_sink_tokens: int = 4
    rolling_prompt_context_before: int = 0
    rolling_prompt_context_after: int = 0
    rolling_media_text_extent: int | None = None
    rolling_static_caption_max_tokens: int = _DEFAULT_ROLLING_STATIC_CAPTION_MAX_TOKENS
    rolling_media_rope_scale: float = 1.0
    # Rephase only reads of the initial singleton media keys at a capped age
    # relative to the chunk's earliest sensor timestamp. Stored K/V and physical
    # visibility clocks stay unchanged. None preserves the original read path.
    rolling_media_sink_age_cap_seconds: float | None = None
    # Translate only current caption T coordinates; initial sink K/V and media
    # history keep their original positions. Fixed preserves the default caption positions.
    rolling_text_position_mode: Literal["fixed", "segment_start", "chunk_start"] = "fixed"

    # The shared bidirectional FixedStepSampler supports SDE only. Keep its
    # configuration intact while optionally selecting the existing AR Euler
    # ODE path. None preserves the fixed-step configuration's AR behavior.
    ar_distilled_sample_type: Literal["sde", "ode"] | None = attrs.field(
        default=None, validator=attrs.validators.optional(attrs.validators.in_(("sde", "ode")))
    )

    # Maximum packed understanding/text KV length used by post-saturation
    # static AR compile. The real prompt length is validated during frame-0
    # prefill, then cached und K/V is padded to this fixed length only for
    # the static compile path so prompt-length differences do not retrace.
    ar_static_und_cache_max_len: int = attrs.field(default=512, validator=attrs.validators.ge(1))

    # Storage format for the AR-inference generation KV cache.
    # None selects BF16 (default, off); "fp8" selects tensor-scale e4m3 FP8.
    kv_cache_dtype: str | None = None

    # Batch decode kernel for the FP8 AR-inference generation KV cache.
    # FP8 encode always uses torch; "triton" selects fused batch decode.
    kv_cache_kernel_impl: str = "triton"

    # NVFP4 quantization of the decoder linear layers, applied right after the checkpoint
    # loads (see ``OmniMoTCausalModel.maybe_convert_linears_to_nvfp4``). None ⇒ off (bf16);
    # "w4a4" ⇒ NVFP4 weights + activations via the vendored FP4 GEMM; "w4a16" ⇒ weight-only via
    # torchao (packed 4-bit weights, bf16 activations). Conversion is post-load
    # (not at __init__) on purpose: DCP loads the bf16 ``weight`` into plain ``nn.Linear``
    # first, and pre-quantized buffers (no ``weight`` param, no lazy-quant) keep the layer
    # ``torch.compile``-clean. ``torch.compile`` / CUDA graphs are optional run-flag add-ons.
    nvfp4_linears: str | None = None

    # Teacher forcing: whether to detach clean K/V in Pass 1.
    # When True, Pass 1 runs under torch.no_grad() and clean K/V
    # are detached (lower memory, no gradient through cache projections).
    # When False, gradients flow through the clean K/V, matching non-replayed
    # teacher forcing at the cost of 2x memory/compute for the clean pass.
    teacher_forcing_detach_clean_kv: bool = False

    # Skip the understanding pathway and the control rows in the noisy replay
    # pass. Clean Pass-1 K/V remain attached when detach_clean_kv=False, so the
    # optimized path preserves gradients through clean video and text context.
    teacher_forcing_target_only_no_text_pass2: bool = False

    # Chunkwise teacher forcing: number of latent frames per causal chunk.
    # The chunk partition is [1, C, C, ...] -- latent frame 0 is always its own
    # singleton chunk (mirroring the VAE's first-frame encoding), so the I2V
    # conditioning frame stays pure clean causal context.
    # Currently implemented for the replayed teacher-forcing path only.
    teacher_forcing_frames_per_chunk: int = 1

    # Probability of removing the complete control vision item from a
    # teacher-forcing transfer sample after VAE encoding. The remaining target
    # item is packed as ordinary single-target teacher forcing, which provides a
    # genuine no-control example instead of conditioning on a zero-valued map.
    # This is disabled by default and has no effect on non-transfer batches.
    teacher_forcing_transfer_control_dropout_rate: float = attrs.field(
        default=0.0,
        validator=attrs.validators.and_(attrs.validators.ge(0.0), attrs.validators.le(1.0)),
    )

    # Alternate bidirectional and teacher-forcing steps. Each cycle runs
    # ``moba_bidirectional_steps`` bidirectional steps followed by
    # ``moba_causal_steps`` teacher-forcing steps (default 1:1). The degenerate
    # patterns select the single-attention ablations: (1, 0) trains
    # bidirectional-only, (0, 1) trains causal-only.
    enable_moba: bool = False
    moba_bidirectional_steps: int = 1
    moba_causal_steps: int = 1

    # Whether the rolling-cache + text varlen offsets are clamped to >=1
    # and the resulting (spurious) LSE is masked to -inf via
    # MergeAttentionsBridge inside three_way_attention_with_memory.
    #
    # The clamp + mask are a workaround for attention kernels that return
    # NaN (or otherwise misbehave) when given a zero-length varlen range.
    # Whether this workaround is *necessary* is BACKEND- and ARCHITECTURE-
    # specific:
    #   - fp32 FA varlen kernels need it (return NaN for empty ranges).
    #   - bf16 FA varlen kernels may not need it (return
    #     out=0, lse=-inf cleanly).
    #   - Other combinations: unknown — verify before disabling.
    #
    # When False, the clamp and the torch.where + bridge are skipped,
    # which is slightly faster.
    #
    # Default is ``True`` (safe / conservative).  To check whether your
    # backend / architecture combination actually needs the workaround,
    # run ``projects/cosmos3/cosmos3/models/mot/three_way_attention_test.py``
    # with the env var override ``CLAMP_EMPTY_VARLEN_KV=false``; if all
    # tests pass on your platform you can safely set this to False.
    #
    # ``None`` preserves the older auto-detection (True for fp32, False
    # for bf16); kept for backwards compatibility.
    clamp_empty_varlen_kv: bool = True

    # Match rCM defaults: keep grad clipping available for opt-in runs, but
    # do not bound gradients unless explicitly enabled.
    grad_clip: bool = False


@attrs.define(slots=False)
class TeacherForcingDCMModelConfig(OmniMoTCausalModelConfig):
    """Config for replayed teacher-forcing dCM on the causal model."""

    teacher_forcing_dcm_total_steps: int = 48
    teacher_forcing_dcm_skipping_interval_steps: int = 1
    teacher_forcing_dcm_sample_timestep_shift: float | None = None
    teacher_forcing_dcm_detach_target_endpoint: bool = True
    teacher_forcing_dcm_teacher_guidance: float = 3.0
    # Caption for the teacher CFG negative branch; retain each sample's system
    # prompt. The empty default preserves existing non-transfer recipes.
    teacher_forcing_dcm_teacher_negative_prompt: str = ""
    # Match transfer inference's "same" metadata mode for single-view videos.
    teacher_forcing_dcm_teacher_negative_prompt_keep_metadata: bool = False
    teacher_forcing_dcm_teacher_load_from: Any = None
    teacher_forcing_dcm_teacher_checkpoint_prefix: str = "auto"
    teacher_forcing_dcm_enable_load_balancing_loss: bool = False
    # TF-dCM evaluates the frozen teacher four times and the student three times
    # per step at CFG=3, skip=1. Retaining each network's gathered parameters
    # across its consecutive forwards avoids redundant FSDP all-gathers.
    teacher_forcing_dcm_defer_fsdp_reshard: bool = False


@attrs.define(slots=False)
class DiscreteConsistencyConfig(DMD2RFConfig):
    """Config for discrete consistency warm-start training before DMD2."""

    dcm_total_steps: int = 48
    dcm_skipping_interval_steps: int = 1
    dcm_timestep_shift: Any = None
    dcm_detach_target_endpoint: bool = True
    dcm_teacher_guidance: float = 3.0
    dcm_loss_scale: float = 100.0
    dcm_enable_load_balancing_loss: bool = False
