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

"""Translate published HF metadata into the shared pipeline configuration."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any, cast

from omegaconf import OmegaConf

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.high_resolution import (
    HighResolutionConfig,
    ResolutionCapability,
)
from cosmos_framework.configs.base.defaults.multiview_attention import (
    MultiviewAttentionConfig,
    MultiviewAttentionMaskConfig,
    upgrade_saved_multiview_attention,
)
from cosmos_framework.configs.base.defaults.removed_multiview_action_conditioning import (
    drop_removed_multiview_action_conditioning,
)
from cosmos_framework.runtime.manifests.mot_hf import (
    _nemotron_text_config,
    normalize_published_architecture,
    published_flex_backend,
    published_model_family,
    published_multiview_attention,
)
from cosmos_framework.trainer.pipelines.mot.config import (
    DiffusionExpertConfig,
    FixedStepSamplerConfig,
    MoTPipelineConfig,
    RectifiedFlowInferenceConfig,
)


def _integral_int(value: Any) -> Any:
    """An integral float published by the transformer metadata (``base_fps: 30.0``) as the int the config declares; else unchanged.

    F12 (2026-10-30): the fallback path only -- the root ``model.config`` block, when it carries the field, is taken as published.
    """
    if isinstance(value, float) and not isinstance(value, bool) and value.is_integer():
        return int(value)
    return value


# A serialized config block's type tag; the schema below names the type itself.
_TYPE_TAG_KEY = "_type"


def _radar_sensor_embedding_slots(architecture: Mapping[str, Any]) -> int:
    """The published surround-radar sensor-embedding row count; absent or null (front radar only, no radar) is 0.

    Without it a 5-radar checkpoint would build the network with no ``radar_sensor_embed`` and its trained rows would not
    load; a malformed value fails here rather than at checkpoint load.
    """
    slots = _integral_int(architecture.get("radar_sensor_embedding_slots"))
    if slots is None:
        return 0
    if isinstance(slots, bool) or not isinstance(slots, int) or slots < 0:
        raise ValueError(f"Published radar_sensor_embedding_slots must be a non-negative integer, got {slots!r}.")
    return slots


def _published_high_resolution(published_settings: Any) -> HighResolutionConfig:
    """The published ``model.config.high_resolution`` block as the shared schema; absent, the disabled default.

    legacy: packages/cosmos3/cosmos3/common/public_model_config.py restores the published root ``model.config`` and
    structures it wholesale as ``OmniMoTModelConfig``, so a checkpoint's declared LR-to-HR capabilities reach the
    model; a config published before the field existed structures to the disabled ``HighResolutionConfig()``. The attrs
    constructors validate the block exactly as the schema does and reject unknown keys.
    """
    block = published_settings.get("high_resolution") if isinstance(published_settings, Mapping) else None
    if block is None:
        return HighResolutionConfig()
    if not isinstance(block, Mapping):
        raise TypeError("Published high_resolution must be a mapping.")
    values = {str(key): value for key, value in block.items() if key != _TYPE_TAG_KEY}
    published_capabilities = values.pop("capabilities", [])
    if isinstance(published_capabilities, (str, bytes)) or not isinstance(published_capabilities, Sequence):
        raise TypeError("Published high_resolution.capabilities must be a list.")
    capabilities: list[ResolutionCapability] = []
    for capability in published_capabilities:
        if not isinstance(capability, Mapping):
            raise TypeError("Each published high-resolution capability must be a mapping.")
        capabilities.append(
            ResolutionCapability(**{str(key): value for key, value in capability.items() if key != _TYPE_TAG_KEY})
        )
    return HighResolutionConfig(**values, capabilities=capabilities)


def _restore_published_action_schedule(config: MoTPipelineConfig, published_settings: Any) -> None:
    """Restore the published action noise schedule (``model.config.rectified_flow_training_config``) onto ``config``.

    legacy: packages/cosmos3/cosmos3/common/public_model_config.py restores the published root ``model.config``
    wholesale, so an action checkpoint trained with ``independent_action_schedule`` samples its action block on the
    ``shift_action`` schedule (omni_mot_model.py ``_action_inference_schedule``). Only these two fields reach inference;
    a config published without them keeps the shared-schedule default.
    """
    block = (
        published_settings.get("rectified_flow_training_config") if isinstance(published_settings, Mapping) else None
    )
    if block is None:
        return
    if not isinstance(block, Mapping):
        raise TypeError("Published rectified_flow_training_config must be a mapping.")
    target = config.rectified_flow_training_config
    if "independent_action_schedule" in block:
        independent = block["independent_action_schedule"]
        if not isinstance(independent, bool):
            raise TypeError("Published independent_action_schedule must be a boolean.")
        target.independent_action_schedule = independent
    if "shift_action" in block:
        shift_action = block["shift_action"]
        # The training schema declares an int (executor.py refuses anything else), so an integral float such as 1.0 is
        # that int and 1.5 or a bool is not a valid published value.
        shift_action = _integral_int(shift_action)
        if shift_action is not None and (isinstance(shift_action, bool) or not isinstance(shift_action, int)):
            raise TypeError("Published shift_action must be an integer or null.")
        target.shift_action = shift_action


def pipeline_config_from_hf(
    model_config: Mapping[str, Any],
    transformer_config: Mapping[str, Any],
    vae_config: Mapping[str, Any] | None = None,
    scheduler_config: Mapping[str, Any] | None = None,
    *,
    precision: str | None = None,
    include_visual: bool = False,
    use_system_prompt: bool = False,
    vae_load_balance_group_size: int = 1,
) -> MoTPipelineConfig:
    """Resolve published metadata once into the value schema training uses; inputs and shared defaults are untouched."""
    published_model = model_config.get("model", {})
    published_settings = published_model.get("config", {}) if isinstance(published_model, Mapping) else {}
    if isinstance(published_settings, Mapping):
        # Refuse a snapshot of the removed separate-camera multiview action conditioning layout; drop its null key.
        published_settings = drop_removed_multiview_action_conditioning(published_settings)
    fixed_step = (
        published_settings.get("fixed_step_sampler_config") if isinstance(published_settings, Mapping) else None
    )
    if fixed_step is not None and not (isinstance(fixed_step, Mapping) and fixed_step.get("t_list")):
        raise ValueError("Published fixed_step_sampler_config must declare a non-empty t_list.")
    declared_family = any(key in transformer_config for key in ("model_type", "backbone_type")) or (
        "model_type" in model_config
    )
    published_architecture = dict(transformer_config)
    # The public multiview publication (Cosmos3-Nano-Transfer-Auto) declares joint_attn_implementation,
    # lidar_state_ch, the expert's num_view_embeddings / lidar_patch_spatial_hw and multiview_attention under the
    # root model.config, which the original instantiates wholesale; the transformer metadata keeps precedence.
    published_expert: Mapping[str, Any] = {}
    if isinstance(published_settings, Mapping):
        for key in ("max_action_dim", "video_temporal_causal", "joint_attn_implementation"):
            if key not in published_architecture and key in published_settings:
                published_architecture[key] = published_settings[key]
        if "joint_attn_implementation" in published_settings and (
            published_settings["joint_attn_implementation"] != published_architecture["joint_attn_implementation"]
        ):
            raise ValueError("Published transformer and model joint_attn_implementation disagree.")
        if "lidar_latent_channel_size" not in published_architecture and "lidar_state_ch" in published_settings:
            published_architecture["lidar_latent_channel_size"] = published_settings["lidar_state_ch"]
        # Surround radar: the per-sensor embedding's row count (front + corners) sizes ``radar_sensor_embed``; the saved
        # root model.config carries it under the training field name, the transformer metadata keeps precedence.
        if "radar_sensor_embedding_slots" not in published_architecture and "radar_sensor_embedding_slots" in (
            published_settings
        ):
            published_architecture["radar_sensor_embedding_slots"] = published_settings["radar_sensor_embedding_slots"]
        # A radar snapshot (tools/export/hf_snapshot.py --radar-tokenizer-checkpoint) declares its radar heads the same
        # way, under the root model.config; a base publication's null radar_state_ch declares none.
        if (
            "radar_latent_channel_size" not in published_architecture
            and published_settings.get("radar_state_ch") is not None
        ):
            published_architecture["radar_latent_channel_size"] = published_settings["radar_state_ch"]
        if isinstance(published_settings.get("diffusion_expert_config"), Mapping):
            published_expert = published_settings["diffusion_expert_config"]
    architecture = (
        normalize_published_architecture(model_config, published_architecture)
        if declared_family
        else published_architecture
    )
    precision = precision or architecture.get("dtype", "bfloat16")
    if precision not in ("float32", "float16", "bfloat16"):
        raise ValueError(f"Unsupported inference compute precision: {precision!r}")
    vae = vae_config or {}
    scheduler = scheduler_config or {}
    if (
        scheduler
        and fixed_step is None
        and (
            scheduler.get("_class_name") != "UniPCMultistepScheduler"
            or scheduler.get("prediction_type") != "flow_prediction"
        )
    ):
        raise ValueError("Shared MoT inference requires the published flow-prediction UniPC scheduler.")
    if scheduler and fixed_step is not None:
        if scheduler.get("_class_name") != "FlowMatchEulerDiscreteScheduler":
            raise ValueError("Published fixed-step checkpoints ship FlowMatchEulerDiscreteScheduler metadata.")
        published_schedule = scheduler.get("fixed_step_sampler_config")
        if isinstance(published_schedule, Mapping) and (
            list(published_schedule.get("t_list", ())) != list(fixed_step["t_list"])
            or published_schedule.get("sample_type", "sde") != fixed_step.get("sample_type", "sde")
        ):
            raise ValueError("Published scheduler and model fixed-step schedules disagree.")
    sampler = RectifiedFlowInferenceConfig(
        num_train_timesteps=scheduler.get("num_train_timesteps", 1000),
        shift=float(scheduler.get("flow_shift", 1.0)),
        use_dynamic_shifting=scheduler.get("use_dynamic_shifting", False),
    )
    if sampler.num_train_timesteps <= 0 or sampler.shift <= 0:
        raise ValueError("Scheduler timestep count and shift must be positive.")

    def expert(key: str, fallback: Any) -> Any:
        return published_expert[key] if key in published_expert else _integral_int(fallback)

    config = MoTPipelineConfig(
        activation_checkpointing=ActivationCheckpointingConfig(mode="none"),
        precision=precision,
        rectified_flow_inference_config=sampler,
        fixed_step_sampler_config=(
            FixedStepSamplerConfig(
                t_list=list(fixed_step["t_list"]), sample_type=str(fixed_step.get("sample_type", "sde"))
            )
            if fixed_step is not None
            else None
        ),
        diffusion_expert_config=DiffusionExpertConfig(
            timestep_range=expert(
                "timestep_range", architecture.get("timestep_scale", 0.001) * sampler.num_train_timesteps
            ),
            patch_spatial=expert("patch_spatial", architecture["latent_patch_size"]),
            load_weights_from_pretrained=expert("load_weights_from_pretrained", True),
            # The published root block's diffusion_expert_config wins for every field it carries (the original instantiates the
            # root block wholesale and never reads the transformer value; F12: the Sim-Auto transformer metadata says
            # ``base_fps: 30.0`` where the root says ``30``); the transformer-level pre-T spellings stay the fallback, an integral
            # float coerced to the declared int there.
            lidar_patch_spatial_hw=expert("lidar_patch_spatial_hw", architecture.get("lidar_patch_spatial_hw")),
            radar_patch_spatial_hw=expert("radar_patch_spatial_hw", architecture.get("radar_patch_spatial_hw")),
            num_view_embeddings=expert("num_view_embeddings", architecture.get("num_view_embeddings", 0)),
            max_vae_latent_side_after_patchify=expert(
                "max_vae_latent_side_after_patchify", architecture.get("max_latent_h", 32)
            ),
            unified_3d_mrope_reset_spatial_ids=expert(
                "unified_3d_mrope_reset_spatial_ids", architecture.get("unified_3d_mrope_reset_spatial_ids", True)
            ),
            unified_3d_mrope_temporal_modality_margin=expert(
                "unified_3d_mrope_temporal_modality_margin",
                architecture.get("unified_3d_mrope_temporal_modality_margin", 0),
            ),
            enable_fps_modulation=expert("enable_fps_modulation", architecture["enable_fps_modulation"]),
            base_fps=expert("base_fps", architecture["base_fps"]),
            enable_vision_modality_embeddings=expert(
                "enable_vision_modality_embeddings", architecture.get("enable_vision_modality_embeddings", False)
            ),
            enable_media_modality_embedding=expert(
                "enable_media_modality_embedding", architecture.get("enable_media_modality_embedding", False)
            ),
            enable_action_modality_embedding=expert(
                "enable_action_modality_embedding", architecture.get("enable_action_modality_embedding", True)
            ),
            enable_sound_modality_embedding=expert(
                "enable_sound_modality_embedding", architecture.get("enable_sound_modality_embedding", True)
            ),
            sound_base_temporal_compression_factor=expert(
                "sound_base_temporal_compression_factor", architecture.get("sound_base_temporal_compression_factor")
            ),
            vision_temporal_position_mode=expert(
                "vision_temporal_position_mode", architecture.get("vision_temporal_position_mode", "latent_index")
            ),
        ),
        state_ch=architecture["latent_channel"],
        lidar_state_ch=architecture.get("lidar_latent_channel_size"),
        lidar_fps=published_settings.get("lidar_fps") if isinstance(published_settings, Mapping) else None,
        radar_state_ch=architecture.get("radar_latent_channel_size"),
        radar_sensor_embedding_slots=_radar_sensor_embedding_slots(architecture),
        radar_fps=published_settings.get("radar_fps") if isinstance(published_settings, Mapping) else None,
        radar_independent_inference_noise=bool(
            published_settings.get("radar_independent_inference_noise", False)
            if isinstance(published_settings, Mapping)
            else False
        ),
        state_t=architecture.get("max_latent_t", 32),
        latent_downsample_factor=vae.get("scale_factor_spatial", 8),
        temporal_compression_factor_vision=vae.get("scale_factor_temporal", 4),
        temporal_compression_factor_sound=architecture.get("temporal_compression_factor_sound", 1),
        max_action_dim=architecture["max_action_dim"],
        num_embodiment_domains=architecture.get("num_embodiment_domains", 32),
        action_io_projector_type=architecture.get("action_io_projector_type", "domain_aware"),
        video_temporal_causal=architecture["video_temporal_causal"],
        vision_gen=architecture.get("vision_gen", True),
        action_gen=architecture.get("action_gen", False),
        sound_gen=architecture.get("sound_gen", False),
        sound_dim=architecture.get("sound_dim"),
        sound_latent_fps=architecture.get("sound_latent_fps", 25),
        joint_attn_implementation=architecture.get("joint_attn_implementation", "two_way"),
        natten_parameter_list=architecture.get("natten_parameter_list"),
        enable_input_bias=architecture.get("enable_input_bias", True),
        exclude_reasoner_weights_from_checkpoint=False,
        high_resolution=_published_high_resolution(published_settings),
    )
    # legacy: the wholesale root model.config carries the packed-token ceiling the LR-to-HR runtime check reads
    # (high_resolution_runtime.validate_high_resolution_runtime); a config without it keeps the schema default.
    if isinstance(published_settings, Mapping) and "max_num_tokens_after_packing" in published_settings:
        max_num_tokens = published_settings["max_num_tokens_after_packing"]
        if isinstance(max_num_tokens, bool) or not isinstance(max_num_tokens, int):
            raise TypeError("Published max_num_tokens_after_packing must be an integer.")
        config.max_num_tokens_after_packing = max_num_tokens
    _restore_published_action_schedule(config, published_settings)
    if vae.get("z_dim", config.state_ch) != config.state_ch:
        raise ValueError("Published VAE latent channels do not match the transformer.")
    if (
        min(
            config.latent_downsample_factor,
            config.temporal_compression_factor_vision,
            config.temporal_compression_factor_sound,
        )
        <= 0
    ):
        raise ValueError("Published compression factors must be positive.")
    if (
        architecture.get("max_latent_w", config.diffusion_expert_config.max_vae_latent_side_after_patchify)
        != config.diffusion_expert_config.max_vae_latent_side_after_patchify
    ):
        raise ValueError("Shared MoT configuration requires equal latent height/width limits.")
    if "multiview_attention_config" in architecture:
        raise ValueError(
            "Unsupported transformer.multiview_attention_config spelling; "
            "published model.config.multiview_attention is composed by the MV1 root-block reader."
        )
    # Keep published pre-T spellings at the metadata boundary. The shared value schema
    # and network use T's single multiview pathway and backend/mask configuration.
    # MV1 owns the separate published root block, including its exporter _type aliases.
    old_backend = architecture.get("flex_attention_backend", "auto")
    enabled = architecture.get("use_multiview_flex_attention", False)
    saved_multiview = {
        "backend": (
            published_flex_backend(old_backend)
            if enabled
            else {"triton": "flex_triton", "flash": "flex_flash"}.get(old_backend, old_backend)
        ),
        "mask": {
            "attention_scope": architecture.get("attention_scope", "all_views"),
            "decomposed_temporal_window_seconds": architecture.get("decomposed_temporal_window_seconds"),
        },
    }
    if enabled:
        if config.joint_attn_implementation not in ("two_way", "multiview"):
            raise ValueError("Published multiview FlexAttention requires the multiview attention pathway.")
        config.joint_attn_implementation = "multiview"
    multiview = OmegaConf.create(deepcopy(saved_multiview))
    upgrade_saved_multiview_attention(multiview)
    multiview_values = OmegaConf.to_container(multiview, resolve=True)
    if not isinstance(multiview_values, dict) or not all(isinstance(key, str) for key in multiview_values):
        raise TypeError("Published multiview attention metadata must be a mapping with string keys.")
    mask_values = multiview_values.pop("mask")
    if not isinstance(mask_values, dict) or not all(isinstance(key, str) for key in mask_values):
        raise TypeError("Published multiview attention mask must be a mapping with string keys.")
    # OmegaConf 2.3 cannot structure the schema's Literal annotations. Reuse the attrs
    # constructors and nested window converters; they also reject unknown saved keys.
    # The mapping checks above establish the string-key invariant for these casts.
    config.multiview_attention = MultiviewAttentionConfig(
        **cast(dict[str, Any], multiview_values),
        mask=MultiviewAttentionMaskConfig(**cast(dict[str, Any], mask_values)),
    )
    if isinstance(published_settings, Mapping) and published_settings.get("multiview_attention") is not None:
        config.multiview_attention = published_multiview_attention(published_settings["multiview_attention"])
    config.ema.enabled = False
    config.parallelism.enable_inference_mode = True
    # legacy: packages/cosmos3/cosmos3/inference.py:OmniInference._get_parallelism_config -- the inference entry's own
    # ParallelismConfig carries the VAE work-sharing group size next to enable_inference_mode (the degrees stay the loader's).
    config.parallelism.vae_load_balance_group_size = vae_load_balance_group_size
    config.vlm_config.use_system_prompt = use_system_prompt
    if declared_family:
        family = published_model_family(model_config, architecture)
        language_dict = {
            key: value
            for key, value in model_config.items()
            if key in {"text_config", "vision_config", "tie_word_embeddings"} or key.endswith("_token_id")
        }
        config.vlm_config.model_instance = {
            "_target_": "cosmos_framework.runtime.manifests.mot_hf.build_published_language_model",
            "family": family,
            "config_dict": language_dict if family == "qwen3_vl" else _nemotron_text_config(model_config),
            "qk_norm_for_text": architecture.get("qk_norm_for_text", True),
            "qk_norm_for_diffusion": architecture.get("qk_norm_for_diffusion", True),
            "include_visual": include_visual and family == "qwen3_vl",
            "include_gen_pathway": architecture.get("use_moe", True),
            "use_und_k_norm_for_gen": architecture.get("use_und_k_norm_for_gen", False),
        }
        config.vlm_config.qk_norm = architecture.get("qk_norm_for_text", True)
        config.vlm_config.tie_word_embeddings = model_config.get("tie_word_embeddings", False)
    return deepcopy(config)
