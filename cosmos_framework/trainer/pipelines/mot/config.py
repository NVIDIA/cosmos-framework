# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import math
from typing import Any, Literal

import attrs
from omegaconf import DictConfig, OmegaConf

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.base.defaults.ema import EMAConfig
from cosmos_framework.configs.base.defaults.high_resolution import (
    HighResolutionConfig,
    convert_non_boolean_float,
    validate_finite_nonnegative,
)
from cosmos_framework.configs.base.defaults.joint_attention import JointAttnImplementation
from cosmos_framework.configs.base.defaults.moe import MoEConfig
from cosmos_framework.configs.base.defaults.multiview_attention import MultiviewAttentionConfig
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.configs.base.defaults.reasoner_schema import VLMConfig
from cosmos_framework.configs.base.defaults.spatial_loss import SpatialLossConfig
from cosmos_framework.configs.core import LazyDict
from cosmos_framework.data.generator.conditioning.camera_pose_sets import CameraPoseConfig
from cosmos_framework.data.generator.conditioning.sr_latent_noise import SRLatentConditionNoiseConfig
from cosmos_framework.model.common.load_balancing_stats import LBLConfig
from cosmos_framework.model.mot.action_io_projector import ACTION_IO_PROJECTOR_TYPES
from cosmos_framework.model.mot.action_stream_projector import ActionStreamProjectorConfig

# Mirrors ``cosmos3.common.args.AttentionIOLayout``. The original schema defined
# these values locally to avoid importing the workspace package in older eval
# images. Keep the same choices here and in ``packages/cosmos3/cosmos3/common/args.py``.
AttentionIOLayout = Literal["sequence_sharded", "replicated"]


@attrs.define(slots=False)
class DiffusionExpertConfig:
    # This determines the range of timesteps before the fourier feature embedding is applied.
    timestep_range: float = 1.0
    # Whether to load the generation pathway weights from pretrained LLM/VLM weights.
    load_weights_from_pretrained: bool = True
    # Whether to add separate learned modality embeddings to image and video generation tokens.
    # Disabled by default to preserve legacy checkpoints and model behavior.
    enable_vision_modality_embeddings: bool = False
    # Whether to add a single shared learned modality embedding to both image and video
    # generation tokens (``media_modality_embed``). Mutually exclusive with
    # ``enable_vision_modality_embeddings``. Disabled by default.
    enable_media_modality_embedding: bool = False
    # Whether to add a learned modality embedding to action generation tokens.
    # Enabled by default to preserve legacy checkpoints and model behavior.
    enable_action_modality_embedding: bool = True
    # Whether to add a learned modality embedding to sound generation tokens.
    # Enabled by default
    enable_sound_modality_embedding: bool = True

    # Zero disables physical rig embeddings. When enabled, N >= 2 reserves camera IDs
    # 0..N-2 and LiDAR ID N-1, even for camera-only inputs. N is the sensor vocabulary
    # size for the model, not the number of sensors selected in a sample.
    # Examples for the rig (N=12, camera IDs 0..10, LiDAR ID 11):
    # - Camera only: selecting camera 8 uses row 8; row 11 is unused.
    # - LiDAR only: uses row 11; no vision_view_ids are needed.
    # - Camera + LiDAR: selected cameras use their physical IDs and LiDAR uses row 11.
    num_view_embeddings: int = 0

    patch_spatial: int = 2
    # None preserves the shared camera/LiDAR/radar patch size used by existing checkpoints.
    # An int selects square patches; (height, width) selects rectangular patches.
    # Any is required here because OmegaConf rejects unions containing tuples.
    lidar_patch_spatial_hw: Any = None
    radar_patch_spatial_hw: Any = None
    max_vae_latent_side_after_patchify: int = (
        52  # Max h/w of the VAE latent after patchification; 52 -> up to ~1664px square (52*32). Was 20 (=640px).
    )

    # Vision/action/sound position information is always provided through
    # Qwen3VL-style 3D mRoPE attention IDs.
    enable_fps_modulation: bool = False
    base_fps: int = 24
    # Base temporal compression factor for SOUND m-RoPE. None = current behavior
    # (sound advances at base_fps positions/sec). Set to the vision tcf (4) to put
    # sound on the same latent-frame temporal grid as vision/action.
    sound_base_temporal_compression_factor: int | None = None
    # Temporal coordinates used for unified_3d_mrope vision tokens.
    # - "latent_index": use latent-frame indexes, optionally shared across camera views.
    # - "uniae_source_right_edge": use UniAE padded-patch right-edge source-frame coordinates.
    vision_temporal_position_mode: str = "latent_index"
    # For unified_3d_mrope: whether spatial (H, W) indices reset to 0 for each vision segment
    unified_3d_mrope_reset_spatial_ids: bool = True
    # Setting the temporal gap on the boundary of the different modalities, default is 0, using a value greater than 0 will add an additional offset on the accumulated temporal offset.
    unified_3d_mrope_temporal_modality_margin: int = 0


@attrs.define(slots=False)
class RectifiedFlowTrainingConfig:
    shift: Any = 5  # Training time shift. If dict, maps resolution (str) to shift value (int)
    shift_image: Any | None = None  # Image-specific shift; None inherits shift
    shift_lidar: int | None = None  # LiDAR-only batches; None preserves the shared vision schedule
    use_dynamic_shift: bool = False  # Whether to use dynamic shifting
    train_time_image_distribution: str = "logitnormal"  # Training time distribution for images
    train_time_video_distribution: str = "logitnormal"  # Training time distribution for videos
    train_time_action_distribution: str = "logitnormal"  # Training time distribution for actions
    train_time_sound_distribution: str = "logitnormal"  # Training time distribution for sound
    train_time_weight: str = "uniform"  # Training time weight
    loss_scale: float = 1.0  # Loss scale
    image_loss_scale: float | None = None  # If set, overrides loss_scale for images
    hr_sr_loss_scale: float = attrs.field(
        default=1.0,
        converter=convert_non_boolean_float,
        validator=validate_finite_nonnegative,
    )
    sound_loss_scale: float | None = None  # If set, overrides loss_scale for sound
    lidar_loss_scale: float | None = None  # If set, overrides loss_scale for lidar
    radar_loss_scale: float | None = None  # If set, overrides loss_scale for radar
    use_discrete_rf: bool = False  # Whether to use discrete formulation of rectified flow

    # user: please adjust this value according to loss_scale to balance the action loss with the video loss.
    # default is 10.0 to align with previous training settings.
    action_loss_weight: float = 10.0
    # Loss weight for the frame-0 initial-state action row a0 (Image2Action; rows flagged by
    # SequencePlan.predict_initial_state). a0 is 1 of T+1 rows in the plain element mean, yet it is
    # the hardest target (absolute camera-frame pose from pixels); >1 rebalances toward it without
    # changing the denominator. 1.0 = disabled (default, no effect on runs without a0).
    action_initial_state_loss_weight: float = 1.0

    # Independent noise schedule for action. When False (default), action shares the sigma
    # sampled from the vision RF on every step — legacy behavior. When True, action samples
    # its own sigma from `rectified_flow_action` using `shift_action`. Action always uses a
    # shared scalar sigma per sample ([B,1]), independent of vision's DF mode.
    independent_action_schedule: bool = False
    shift_action: int | None = None  # must be int; None → inherit `shift` (which must also be int)

    # Independent noise schedule for sound. When False (default), sound shares the vision
    # sigma schedule, reindexed to the dense audio-bearing subset. When True, sound samples
    # its own scalar sigma per sample ([B,1]) from `rectified_flow_sound` using `shift_sound`.
    independent_sound_schedule: bool = False
    shift_sound: int | None = None  # must be int; None → inherit `shift` (which must also be int)

    # When True, per-instance flow-matching loss is normalized by the count of
    # active (noisy) elements rather than all elements — preserves sum/active_count
    # semantics so conditioning-heavy samples (e.g. I2V, forward_dynamics, diffusion
    # forcing, AR rollout teacher-forcing) contribute gradient on par with K=0
    # samples. With .mean() the gradient of a K-conditioned sample is scaled by
    # (T-K)/T, which undertrains the attend-to-clean-history dynamics. Kept
    # False by default to preserve legacy loss magnitudes; enable for AR/DF training.
    normalize_loss_by_active: bool = False

    # None preserves the legacy strategy-dependent item mean: teacher forcing
    # excludes fully conditioned items, other strategies include them. Set
    # False to match the bidirectional teacher's denominator, including zero-loss
    # control items; this is independent of per-item active-token normalization.
    exclude_fully_conditioned_items: bool | None = None

    # Loss reduction mode for all supervised modalities.
    #
    # With "local_item_mean" (default), vision loss is a mean over each rank's items, and
    # FSDP/DDP averages gradients across ranks — so every *rank* contributes equally
    # regardless of how many image/video items it holds ("rank-level averaging").
    # When ranks carry different item counts this over-weights items on sparse ranks.
    #
    # With "global_sample_mean", image/video/action/sound/LiDAR/radar losses are independently normalized
    # by each modality's global sample count, then summed with their configured weights.
    # This counteracts FSDP/DDP rank-level gradient averaging so every *sample*
    # contributes equally within its modality, for homogeneous and mixed batches.
    # Images use `image_loss_scale` (falling back to `loss_scale`), videos use
    # `loss_scale`, and action/sound/LiDAR/radar retain their own configured loss weights.
    # Denominators count logical samples contributing supervision, after averaging
    # their timestep-weighted supervised item losses;
    # neither tokens, clean controls, nor missing modalities add to those counts.
    # Weights are never renormalized, including when a modality is globally absent.
    # This intentional objective change applies per microbatch; gradient accumulation
    # and independently weighted MoE auxiliary losses keep their existing semantics.
    # Select this behavior independently of the dataloader class. "local_item_mean" preserves
    # local rank-level averaging, including mixed image/video item weights.
    # "global_token_mean" averages supervised packed tokens across modalities/ranks,
    # weighting each modality mean by its token fraction and existing loss scale.
    # Zero-scale terms are excluded from both the loss and the token denominator.
    # This mode always normalizes by active tokens, overriding normalize_loss_by_active=False.
    # HR/SR and initial-action-row multipliers are preserved in the numerator.
    # Timestep weighting remains in effect; conditioning/padding is excluded.
    loss_reduction_mode: Literal["local_item_mean", "global_sample_mean", "global_token_mean"] = "local_item_mean"
    # Share of training draws placed at the terminal step sigma = 1, one coin per sample (generation/diffusion/
    # terminal_noise.py): the vision draw (images and videos) and the action draw. 0 draws no coin (bit-exact off).
    video_terminal_noise_prob: float = 0.0
    action_terminal_noise_prob: float = 0.0


@attrs.define(slots=False)
class RectifiedFlowInferenceConfig:
    scheduler_type: str = "unipc"  # Scheduler type
    num_train_timesteps: int = 1000
    shift: float = 1
    use_dynamic_shifting: bool = False
    # UniPC only. ``[clean_edge, noisy_edge]`` in logit(sigma): the sampler's steps sit at equal-mass quantiles of
    # a log-SNR plateau (flat on the edges, unit exponential tails) instead of the shifted uniform grid, and the
    # network gets the continuous sigma * num_train_timesteps instead of the integer timestep. The shift is ignored;
    # an optional third value [clean_edge, noisy_edge, start_logit] sets the logit(sigma) of the first step
    # (default about 8.70, the shift-6 grid's start). None keeps the shifted grid with integer timesteps, exactly as
    # before. For 720p I2V the decision density of the training latents fits [-1.35, 5.65]. Override with
    # model.config.rectified_flow_inference_config.plateau_schedule=[-1.35,5.65].
    plateau_schedule: list[float] | None = None
    # Radar's own UniPC sampling shift at inference (inference only; training is unchanged). None keeps
    # radar on the sampler's shared grid, exactly as before. Set, the radar entries of each sample step on
    # their own grid: the same base steps warped by this shift instead of the vision shift, with the radar
    # tokens' timestep embedding following that grid. This config applies to bidirectional radar batches,
    # which must then sample with UniPC and carry radar in every sample. A request's ``shift_radar`` takes
    # precedence. Causal radar inference uses the shared shift unless the request sets ``shift_radar``.
    # The gain is empirical: training
    # keeps radar on the shared grid, so sampling sees (camera, radar) timestep pairs training never saw, and the
    # KPI evidence is from the legacy radar DiT only. A config-level value also applies to the training-time
    # every_n_draw_sample sampling, which uses the same executor.
    shift_radar: float | None = None


@attrs.define(slots=False)
class FixedStepSamplerConfig:
    """Config for the fixed-step sampler used by distilled models.

    Uses a fixed sigma schedule instead of a smooth multi-step solver.

    Mirrors the constructor args of ``FixedStepSampler``.
    """

    # Discrete noise-level schedule (descending, excluding the final 0.0 step).
    # Convention: exclude the final 0.0 step — FixedStepSampler appends it automatically.
    # Values must be descending. Using 0.999 instead of 1.0 avoids numeric edge cases at sigma=1.
    t_list: list[float] = [0.999, 0.75, 0.5, 0.25]
    # Distilled fixed-step sampling uses stochastic re-noising at each step.
    sample_type: str = "sde"


@attrs.define(slots=False)
class ActionStreamLossConfig:
    """Weights of the per-stream action terms (defaults: CAM UVA's own; Ultra midtraining's recipe sets its own). The terms
    themselves are ``trainer/pipelines/mot/action_stream_loss.py``'s; this config sits with the pipeline config, which
    inference imports without the training code."""

    camera_trajectory_loss_weight: float = 1.0
    gripper_width_loss_weight: float = 0.1


# Preserve the original recipe fields and initialize the pipeline through its config.
@attrs.define(slots=False)
class CaptionAuxiliaryConfig:
    roi_weighting_enabled: bool = False
    # Each enabled camera/caption retains the original bounded observation budget.
    max_objects_per_camera: int = 48
    include_static_objects: bool = True
    seed: int = 0
    roi_target_share: float = 0.20
    roi_max_multiplier: float = 32.0
    roi_spatial_dilation: int = 1
    roi_temporal_dilation: int = 1

    def __attrs_post_init__(self) -> None:
        if not self.roi_weighting_enabled:
            return
        if self.max_objects_per_camera <= 0:
            raise ValueError("Caption object budget must be positive")
        if (
            not 0 < self.roi_target_share < 1
            or not math.isfinite(self.roi_max_multiplier)
            or self.roi_max_multiplier < 1
        ):
            raise ValueError("ROI target share must be in (0, 1) and multiplier at least one")
        if min(self.roi_spatial_dilation, self.roi_temporal_dilation) < 0:
            raise ValueError("ROI dilation must be nonnegative")


@attrs.define(slots=False)
class MoTPipelineConfig:
    """
    Configuration owned by the MoT pipeline.

    The existing model.* surface is retained for recipe and data-config compatibility.
    Training fields on that surface supply defaults to the separate MoTExecutorConfig;
    the executor receives an independent projection, not this complete config.
    """

    tokenizer: LazyDict = None
    load_vision_tokenizer: bool = True
    """Instantiate the vision tokenizer.

    Reasoner-only inference disables this to avoid loading the generation VAE.
    """

    lidar_tokenizer: LazyDict | None = None
    """VAE for the LiDAR range-view stream, alongside the camera VAE in ``tokenizer``.

    When set, a sample's ``lidar`` items are encoded and decoded by this VAE, which lets
    one sample carry both camera clips and LiDAR range clips. Its ``latent_ch`` is
    expected to differ from ``state_ch``; LiDAR keeps its own width through its own
    projections in the network, so ``lidar_state_ch`` must be set to the same value.
    """

    radar_tokenizer: LazyDict | None = None
    """VAE for the radar/map polar-grid stream, alongside the camera VAE in ``tokenizer``.

    Radar and map share this tokenizer: both are 6-channel range×azimuth clips.
    There is no published checkpoint yet, so the Hydra default keeps
    ``load_checkpoint=False`` until a trained iterate is exported.
    """

    lidar_state_ch: int | None = None
    """LiDAR VAE latent channel count, i.e. the width of the network's LiDAR heads."""

    lidar_fps: float | None = None
    """Sweep rate in Hz of LiDAR items, the counterpart of the camera's per-sample fps.

    With the LiDAR VAE's temporal compression this converts a LiDAR latent index to
    seconds, which is what puts the two sensors' latents on one mRoPE time axis.
    """

    radar_sensor_embedding_slots: int = 0
    """Surround radar: one zero-initialised learned embedding row per radar sensor slot (0 = front, 1.. = the dataset's
    ``radar_surround_sensors`` in order, unless SequencePlan.radar_sensor_slots supplies stable registry IDs), added
    to every token of that sensor's map and radar items. 0 (default): no
    module, no parameters."""

    radar_state_ch: int | None = None
    """Radar VAE latent channel count, i.e. the width of the network's radar heads.

    The radar VAE is as wide as the LiDAR one (128), but the two are sized from their own
    fields because nothing ties the two sensors' widths together.
    """

    radar_independent_inference_noise: bool = False
    """Draw joint camera + radar inference noise from a radar-specific seed stream.

    Off (legacy), radar items reuse the sample's seed, and because ``arch_invariant_rand`` restarts its
    RNG per call the leading radar noise equals the camera noise -- unlike training, where the streams
    are independent. On, radar items of samples that also carry vision derive their seed from
    (sample seed, radar domain tag, item index), as LiDAR does (01399e748ae). Radar-only samples keep
    the sample seed. Changing it changes every radar draw, so arms compared against each other must
    share the setting.
    """

    radar_fps: float | None = None
    """Cycle rate in Hz of radar items, the counterpart of ``lidar_fps``.

    Radar cycles at 20 Hz against LiDAR's 10 Hz, and its VAE does not compress time, so
    this is what places a radar scan on the mRoPE time axis the other streams share.
    """

    net: LazyDict = None
    ema: EMAConfig = attrs.field(factory=EMAConfig)

    # Parallelism (CP, CFGP, FSDP, DP) and FSDP reduce-dtype configuration.
    parallelism: ParallelismConfig = attrs.field(factory=ParallelismConfig)

    # Routed MoE expert options (the native experts' grouped GEMM). Applied in ``build_net`` and the inference loaders.
    moe: MoEConfig = attrs.field(factory=MoEConfig)

    # Tensor layout at the attention boundary when context parallelism is enabled.
    attention_io_layout: AttentionIOLayout = "sequence_sharded"

    # Keep the raw CP data window on the host and release raw vision CUDA inputs
    # immediately after slot-0 tokenization. Memory-constrained CP experiments
    # opt in; the model default remains disabled.
    release_cp_raw_batch_after_preprocessing: bool = False

    # torch.compile knobs (enabled, compiled_region, dynamic, ...).
    compile: CompileConfig = attrs.field(factory=CompileConfig)

    # Post-training quantization + ModelOpt FP8 checkpoint metadata. Mirrored
    # from Cosmos3OmniConfig.quantization (see ``inference/model.py``) so
    # ``build_net`` can read modelopt_fp8_checkpoint_path / target_fqns without
    # reaching outside the model config schema.
    quantization: QuantizationConfig = QuantizationConfig()

    # Activation-checkpointing policy (trade-off between memory and speed).
    activation_checkpointing: ActivationCheckpointingConfig = ActivationCheckpointingConfig()

    # Model parameter / activation dtype (consumed by MixedPrecisionPolicy and
    # ``model.precision`` for LowPrecisionCallback). One of "bfloat16",
    # "float16", "float32".
    precision: str = "bfloat16"

    # LoRA (parameter-efficient fine-tuning). When `lora_enabled=True`,
    # `OmniMoTModel.build_net` injects custom LoRA adapters BEFORE FSDP wrap on
    # the meta-device network, then re-initializes lora_A/lora_B after
    # to_empty + init_weights. Pair with `optimizer.keys_to_select=["lora_"]`
    # and `checkpoint.keys_to_skip_loading=[..., "lora_"]`.
    lora_enabled: bool = False
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_target_modules: str = "q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen"
    # Per-expert LoRA on the stacked routed experts (gate_up_proj / down_proj are [num_experts, ...]
    # parameters, not nn.Linear). Used only for path-qualified entries of `lora_target_modules` that
    # name an experts module, e.g. "mlp_moe_gen.experts". The rank must be a multiple of 8;
    # scale = alpha / rank.
    lora_expert_rank: int = 0
    lora_expert_alpha: float = 0.0

    # Rectified flow configs
    rectified_flow_training_config: RectifiedFlowTrainingConfig = attrs.field(factory=RectifiedFlowTrainingConfig)
    rectified_flow_inference_config: RectifiedFlowInferenceConfig = attrs.field(factory=RectifiedFlowInferenceConfig)

    # Optional fixed-step sampler for distilled models (None for base models).
    fixed_step_sampler_config: FixedStepSamplerConfig | None = None

    # Model configs
    vlm_config: VLMConfig = attrs.field(factory=VLMConfig)
    diffusion_expert_config: DiffusionExpertConfig = attrs.field(factory=DiffusionExpertConfig)
    # Training data keys
    input_video_key: str = "video"
    input_image_key: str = "images"  # key to fetch input image from data_batch
    input_caption_key: str = "ai_caption"  # Key used to fetch input captions

    # State and sequence shapes
    state_ch: int = 16  # for latent model, ref to the latent channel number
    state_t: int = 8  # for latent model, ref to the latent number of frames
    latent_downsample_factor: int = 8
    # Explicit geometry shared by recipe and published-checkpoint construction.
    # Defaults preserve the network's historical training constructor values.
    temporal_compression_factor_vision: int = 4
    temporal_compression_factor_sound: int = 1
    resolution: str = "512"
    max_num_tokens_after_packing: int = 13312  # Final num tokens after sequence packing
    high_resolution: HighResolutionConfig = attrs.field(factory=HighResolutionConfig)

    # Which joint understanding + generation attention pathway a run takes. Note that every
    # value disallows and removes "End-of-Vision" or other text tokens in the generation tower.
    #
    # * "two_way": the ordinary dense within-sample GEN attention.
    # * "three_way": the split the NATTEN sparsity path needs; use it only for that.
    # * "multiview": the multiview-aware GEN attention, whose UND pass is shared and whose GEN
    #   pass runs as ``multiview_attention.backend`` selects -- a masked FlexAttention call or
    #   the maskless folds. This is what turns multiview attention on; there is no second flag.
    #
    # Naming the *pathway* is not the same as naming the pack shape, and the two are read
    # separately: "multiview" packs exactly as "two_way" does, which ``packing_layout`` below is
    # what says so. Compare against this field where the pathway is the question, and go through
    # ``packing_layout`` where the packing or the context-parallel shard is.
    joint_attn_implementation: JointAttnImplementation = "two_way"

    # Inference only. Reuse the text K/V of the first denoising step for the later steps when a
    # pack holds more than one sample. The cache was written for one sample per pack; a larger pack
    # needs per-sample text offsets and varlen attention, and is not yet checked for equal results on
    # the real model. False recomputes the text each step for such packs (correct, but slower).
    # A single-sample pack always reuses the text K/V.
    inference_text_kv_reuse_multi_sample: bool = False

    # Whether the within-sample GEN attention is multiview-aware, which attention it runs as
    # (the maskless decomposition or a masked FlexAttention call), and under what mask.
    multiview_attention: MultiviewAttentionConfig = MultiviewAttentionConfig()
    # Rotary CaPE from the batch's per-sample camera start poses (data/generator/conditioning/camera_pose_sets.py,
    # model/mot/attention/pose_rotary_cape.py); "none" (the default) builds and applies nothing.
    camera_pose: CameraPoseConfig = attrs.field(factory=CameraPoseConfig)

    # Per-layer NATTEN parameters
    # Must use "three_way" attention if used.
    # If None, all attention layers remain dense.
    # If not None, must be a list exactly the size of number of layers, and each layer can be either
    # None (dense) or a dictionary, with at least 'kernel_size' or 'kernel_size_float' keys
    # specifying sparsity. NATTEN parameters 'dilation' and 'stride' may also be specified either as
    # static integers, or as floating point values that will be mapped to their domain during
    # runtime. Integer parameters should never be mixed with floating point ones.
    #
    # Floating point parameters are highly recommended, unless the use case will have a fixed token
    # layout (input resolution).
    #
    # Examples:
    #   Interleaved sliding window layers, "GPT-OSS"-style, with static window size:
    #     natten_parameter_list = [None if layer_idx % 2 != 0 else {"kernel_size": (8, 8)}]
    #   Layers with odd indices ("None"s) will use dense attention, and layers with an even indices
    #   will use a static sliding window size of 8x8.
    #
    #   Interleaved sliding window layers, "GPT-OSS"-style, with input-dependent window size:
    #     natten_parameter_list = [None if layer_idx % 2 != 0 else {"kernel_size_float": (0.5, 0.5)}]
    #   Layers with odd indices ("None"s) will use dense attention, and layers with an even indices
    #   will use a dynamic window size that is 50% of the input along each of the two dimensions.
    #
    #   Interleaved sliding window and dilated layers, "DiNAT"-style:
    #     natten_parameter_list = [
    #       {
    #           "kernel_size_float": (0.5, 0.5),
    #           "dilation_float": (1.0, 1.0),
    #       } if layer_idx % 2 != 0 else {
    #           "kernel_size_float": (0.5, 0.5),
    #       }
    #     ]
    #   All layers will use a dynamic window size that is 50% of the input along each of the two
    #   dimensions. Layers with odd indices will also dilate to the maximum level possible.
    #
    natten_parameter_list: list | None = None

    # Temporal causality for training autoregressive video generation models.
    # When enabled, applies temporal causal attention to generation supertokens.
    # Each supertoken is num_action_tokens_per_supertoken action tokens followed
    # by H*W vision tokens; the value is stamped onto the packed sequence by the
    # temporal-causal packer and read by attention/KV-cache code unchanged.
    # Only supports image2video modes (with or without actions).
    # Requires joint_attn_implementation="three_way".
    video_temporal_causal: bool = False

    # "none":             standard joint denoising (shared σ, no clean context)
    # "teacher_forcing":  all frames noised with shared σ; clean history via cross-attention
    # "diffusion_forcing": each latent frame gets independent σ ~ Uniform[0,1]
    # "teacher_forcing_dcm": replayed teacher-forcing discrete-time consistency distillation
    causal_training_strategy: str = attrs.field(
        default="none",
        validator=attrs.validators.in_({"none", "teacher_forcing", "diffusion_forcing", "teacher_forcing_dcm"}),
    )

    # Load balancing loss config.
    lbl: LBLConfig = attrs.field(factory=LBLConfig)

    # vision configs
    vision_gen: bool = True  # whether to use vision related parameters and condition/generate vision tokens

    # action configs
    action_gen: bool = False  # whether to use action related parameters and condition/generate action tokens
    # Action schema consumed by the model. Legacy configs omit this field and
    # therefore retain the historical native action contract.
    action_schema: Literal["native", "unified_v1"] = attrs.field(
        default="native",
        validator=attrs.validators.in_({"native", "unified_v1"}),
    )
    # Schema-space normalization controls must live with the model config so
    # consolidated checkpoints can reconstruct action postprocessing.
    action_global_asinh: bool = False
    action_metric_gripper: bool = False
    max_action_dim: int = 32  # maximum dimension of the action space, we need to pad the data to this dimension.
    num_embodiment_domains: int = 32  # number of action domains/types supported by the I/O projectors
    # Selects both action2llm and llm2action together so experiments cannot accidentally
    # compare a hybrid encoder/decoder pair. Legacy configs retain domain-aware behavior.
    action_io_projector_type: str = attrs.field(
        default="domain_aware",
        validator=attrs.validators.in_(ACTION_IO_PROJECTOR_TYPES),
    )
    # The action stream slots of action_io_projector_type="shared_slot_linear" (model/mot/action_stream_projector.py);
    # read only under that type. Always present: OmegaConf cannot create an Optional node of a class with factory defaults.
    action_stream_projector: ActionStreamProjectorConfig = attrs.field(factory=ActionStreamProjectorConfig)
    # Per-stream action loss terms in place of the uniform action term (trainer/pipelines/mot/action_stream_loss.py).
    action_stream_loss: ActionStreamLossConfig | None = None

    # sound configs
    sound_gen: bool = False  # whether to use sound related parameters and condition/generate sound tokens
    sound_tokenizer: LazyDict | None = None  # Sound tokenizer config (e.g., AVAE)
    sound_dim: int | None = None  # Sound latent channel size (e.g., 64 for AVAE 48kHz)
    sound_latent_fps: int = 25  # Sound tokenizer's latent rate (e.g., 48kHz / 1920 hop = 25 Hz)

    # Super-resolution: Gaussian noise on the LR conditioning latent of SR samples during training (L1).
    # None disables it. See projects/cosmos3/cosmos3/models/utils/sr_latent_noise.py.
    sr_latent_condition_noise: SRLatentConditionNoiseConfig | None = None

    # When False, removes bias from vae2llm, sound2llm, and the two Linear layers inside
    # time_embedder.  These biases seem to inject token-constant DC offsets that dominate
    # the MoE router input and create prompt invariant routing.  This is observed empirically
    # in the 30B-A3B checkpoint.
    enable_input_bias: bool = True

    # When True, ``OmniMoTModel.state_dict`` / ``load_state_dict`` skip the
    # reasoner (und) pathway weights under ``language_model`` — i.e. every key
    # WITHOUT a ``_moe_gen`` suffix (including ``visual`` / ``lm_head`` /
    # ``embed_tokens``).  These are not written to checkpoints and are left
    # untouched on load (typically already populated from the HF pretrained
    # backbone).  Generation-pathway (``_moe_gen``) and VFM heads are saved /
    # loaded as usual.
    exclude_reasoner_weights_from_checkpoint: bool = False

    # Optional per-layer generator-side text attention value scaling (``TextValueScale`` in
    # ``model/mot/network.py``). Mapping with ``s0`` (per-layer positive finite floats) and
    # ``parameterization`` ("fixed", "exp", or "linear"). None disables text value scaling.
    text_value_scaling: dict[str, Any] | None = None


@attrs.define(slots=False)
class MoTExecutorConfig:
    """Training settings consumed by the MoT executor, without networks or codecs."""

    caption_auxiliary: CaptionAuxiliaryConfig = attrs.field(factory=CaptionAuxiliaryConfig)
    rectified_flow_training_config: RectifiedFlowTrainingConfig = attrs.field(factory=RectifiedFlowTrainingConfig)
    spatial_loss: SpatialLossConfig | None = None
    action_stream_loss: ActionStreamLossConfig | None = None
    ema: EMAConfig = attrs.field(factory=EMAConfig)
    lbl: LBLConfig = attrs.field(factory=LBLConfig)
    resolution: str = "512"
    vision_gen: bool = True
    action_gen: bool = False
    sound_gen: bool = False
    lidar_state_ch: int | None = None
    radar_state_ch: int | None = None
    attention_io_layout: AttentionIOLayout = "sequence_sharded"
    release_cp_raw_batch_after_preprocessing: bool = False
    causal_training_strategy: str = attrs.field(
        default="none",
        validator=attrs.validators.in_({"none", "teacher_forcing", "diffusion_forcing", "teacher_forcing_dcm"}),
    )


def make_executor_config(config_type: type | None = None) -> DictConfig:
    """Preserve model.* defaults while allowing independent executor.config.* overrides."""
    config = OmegaConf.structured(
        MoTExecutorConfig() if config_type is None else config_type(), flags={"allow_objects": True}
    )

    def link_fields(node: DictConfig, path: str) -> None:
        # Link individual settings, not whole nested configs: a Hydra override
        # of executor.config.ema.rate must not follow an alias into model.config.
        for name in node:
            # ROI and spatial loss are executor-owned training policy.
            # Ordinary model configs (including serialized YAML roots) need no
            # such fields.
            if path == "model.config" and name in ("caption_auxiliary", "spatial_loss"):
                continue
            value = node[name]
            source = path + "." + str(name)
            if isinstance(value, DictConfig):
                link_fields(value, source)
            else:
                node[name] = "${" + source + "}"

    link_fields(config, "model.config")
    return config
