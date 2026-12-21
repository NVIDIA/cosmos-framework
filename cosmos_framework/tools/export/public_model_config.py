# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from typing import Any

_PUBLIC_TARGET_KEY = "_target"
_PUBLIC_TYPE_KEY = "_type"
_CLASS_NAME_KEY = "class_name"
_CONFIG_NAME_KEY = "config_name"
_TYPE_KEY = "_type"
_TARGET_KEY = "_target_"

_PUBLIC_VFM_URI_PREFIX = "cosmos3://vfm/"
_FRAMEWORK_REASONER_CONFIG_PREFIX = str(Path(__file__).resolve().parents[2] / "model/reasoner") + "/"

# Config modules that live under projects/cosmos3/cosmos3/configs/simulation/defaults in i4
# and release into cosmos_framework.configs.base.defaults. Unlike the model modules
# above, the leaf name can change on release -- mapping_config.toml renames
# flex_attention.py to causal_flex_attention.py, while replay_attention.py keeps its
# name -- so each pair is stored as (i4 leaf, released leaf). Both directions are
# derived from this one list for the same reason as above.
#
# That rename was originally forced by a collision: the non-causal config module was
# also called flex_attention.py. It is multiview_attention.py now, so the two no longer
# collide, but the released leaf is kept as it is because it is a published name.
_INTERACTIVE_RELEASED_CONFIG_MODULES = (
    ("flex_attention", "causal_flex_attention"),
    ("replay_attention", "replay_attention"),
)

_INTERACTIVE_CONFIG_REVERSE_RULES = tuple(
    (
        f"cosmos_framework.configs.base.defaults.{released}.",
        f"projects.cosmos3.cosmos3.configs.simulation.defaults.{internal}.",
    )
    for internal, released in _INTERACTIVE_RELEASED_CONFIG_MODULES
)

_TARGET_ALIASES = {
    "projects.cosmos3.cosmos3.configs.base.defaults.vlm.create_qwen2_tokenizer_with_download": "create_qwen2_tokenizer_with_download",
    "projects.cosmos3.cosmos3.configs.base.defaults.vlm.create_vlm_config": "create_vlm_config",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Nemotron3DenseVLMoTConfig.from_json_file": "nemotron3_dense_vl_mot_config_from_json_file",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Nemotron3DenseVLTextForCausalLM": "nemotron3_dense_vl_text_for_causal_lm",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Qwen3VLMoTConfig.from_json_file": "qwen3_vl_mot_config_from_json_file",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Qwen3VLMoeMoTConfig.from_json_file": "qwen3_vl_moe_mot_config_from_json_file",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Qwen3VLMoeTextForCausalLM": "qwen3_vl_moe_text_for_causal_lm",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Qwen3VLTextForCausalLM": "qwen3_vl_text_for_causal_lm",
    "projects.cosmos3.cosmos3.models.vlm.qwen3_vl_moe.qwen3_vl_moe.AuxLossFreeLoadBalancingConfig": "qwen3_vl_moe_aux_loss_free_load_balancing_config",
    "projects.cosmos3.cosmos3.models.vlm.qwen3_vl_moe.qwen3_vl_moe.CosineRouterConfig": "qwen3_vl_moe_cosine_router_config",
    "projects.cosmos3.cosmos3.models.omni_mot_model.OmniMoTModel": "omni_mot_model",
    # Autoregressive causal inference model. It lives under cosmos3/models in i4
    # but releases into the same cosmos_framework.model.generator namespace as
    # the bidirectional model.
    "projects.cosmos3.cosmos3.models.omni_mot_causal_model.OmniMoTCausalModel": "omni_mot_causal_model",
    "projects.cosmos3.cosmos3.processors.build_processor_lazy": "build_processor_lazy",
    # The exporter records this target by its PACKAGE path, because the config imports the class
    # through lidar_tokenizer/__init__.py. Keyed on the module path alone the alias never fires on
    # a real export, and --student-only-checkpoint-metadata aborts exactly as it did before the
    # alias existed. Both spellings map to the same alias; the module path is listed LAST so the
    # inverted table resolves the alias to a directly importable module rather than relying on the
    # package __getattr__.
    "projects.cosmos3.tokenizer.lidar_tokenizer.LidarTokenizerV1Interface": "lidar_tokenizer_v1_interface",
    "projects.cosmos3.tokenizer.lidar_tokenizer.lidar_tokenizer_v1.LidarTokenizerV1Interface": "lidar_tokenizer_v1_interface",
    "projects.cosmos3.tokenizer.lidar_tokenizer.range_projection.LidarRangeProjectionConfig": "lidar_range_projection_config",
    "projects.cosmos3.tokenizer.radar_tokenizer.radar_tokenizer.RadarTokenizerInterface": "radar_tokenizer_interface",
    "projects.cosmos3.cosmos3.tokenizers.audio.avae.AVAEInterface": "avae_interface",
    "projects.cosmos3.cosmos3.tokenizers.wan2pt2_vae_4x16x16.Wan2pt2VAEInterface": "wan2pt2_vae_interface",
    "projects.cosmos3.tokenizer.lidar_tokenizer.lidar_tokenizer_v0.LidarTokenizerV0Interface": "lidar_tokenizer_v0_interface",
}

_TYPE_ALIASES = {
    "projects.cosmos3.cosmos3.configs.base.defaults.activation_checkpointing.ActivationCheckpointingConfig": "activation_checkpointing_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.compile.CompileConfig": "compile_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.ema.EMAConfig": "ema_config",
    "cosmos_framework.configs.base.defaults.moe.MoEConfig": "moe_config",
    "cosmos_framework.data.generator.conditioning.camera_pose_sets.CameraPoseConfig": "camera_pose_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.MultiviewAttentionConfig": "flex_attention_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.MultiviewAttentionMaskConfig": "flex_attention_mask_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.CrossViewAttentionMaskConfig": "cross_view_attention_mask_config",
    # CrossViewTemporalWindowConfig became CrossViewAttentionMaskConfig (mask.cross_view). Configs saved before
    # keep its `_type`, so the alias stays for their export and restore; upgrade_saved_multiview_attention then
    # replaces the node.
    "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.CrossViewTemporalWindowConfig": "cross_view_temporal_window_config",
    # SameViewTemporalWindowConfig was removed. Configs saved while it existed still carry its `_type`, so the
    # alias stays for their export and restore; upgrade_saved_multiview_attention then drops the node.
    "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.SameViewTemporalWindowConfig": "same_view_temporal_window_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.DiffusionExpertConfig": "diffusion_expert_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.FixedStepSamplerConfig": "fixed_step_sampler_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.HighResolutionConfig": "high_resolution_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.ResolutionCapability": "resolution_capability",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.LBLConfig": "lbl_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.OmniMoTModelConfig": "omni_mot_model_config",
    "projects.cosmos3.cosmos3.models.omni_mot_causal_model.OmniMoTCausalModelConfig": "omni_mot_causal_model_config",
    "projects.cosmos3.cosmos3.configs.simulation.defaults.flex_attention.CausalFlexAttentionConfig": "causal_flex_attention_config",
    "projects.cosmos3.cosmos3.configs.simulation.defaults.flex_attention.CausalFlexAttentionMaskConfig": "causal_flex_attention_mask_config",
    "projects.cosmos3.cosmos3.configs.simulation.defaults.replay_attention.TeacherForcingReplayPolicyConfig": "teacher_forcing_replay_policy_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.RectifiedFlowInferenceConfig": "rectified_flow_inference_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.RectifiedFlowTrainingConfig": "rectified_flow_training_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.parallelism.ParallelismConfig": "parallelism_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.quantization.QuantizationConfig": "quantization_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.vlm.PretrainedWeightsConfig": "pretrained_weights_config",
    "projects.cosmos3.cosmos3.configs.base.defaults.vlm.VLMConfig": "vlm_config",
    "projects.cosmos3.cosmos3.models.utils.load_balancing_stats.LBLConfig": "lbl_config",
    "projects.cosmos3.tokenizer.lidar_tokenizer.range_projection.LidarRangeProjectionConfig": "lidar_range_projection_config",
}

# Config objects can be serialized as either `_type` or `_target_` depending on
# whether they came from structured config metadata or LazyCall construction.
_TARGET_ALIASES.update(_TYPE_ALIASES)

_ALIAS_TARGETS = {alias: target for target, alias in _TARGET_ALIASES.items()}
_ALIAS_TYPES = {alias: target for target, alias in _TYPE_ALIASES.items()}

# LazyConfig can serialize the shorter package re-export path. Normalize it to
# the implementation path so both spellings use the same alias and restore target.
# G2a (2026-10-31), declared adaptation for the cosmos3 refactor's shadow runtime (the framework package; the kept
# migration manifests were retired with the workspace, main 5f9c2eed886): the string-path counterpart of the import rewrites. Every alias-table entry that has a
# home on the shadow tree maps canonical i4 path <-> shadow path (derived from spec/MIGRATION_MANIFEST*.tsv rows plus the i4
# vlm -> reasoner rename and the one class rename OmniMoTModelConfig -> MoTPipelineConfig; the test regenerates it from the
# manifest). The two model classes (OmniMoTModel, OmniMoTCausalModel) have no shadow class and keep their canonical paths.
# Restore direction: the i4 tree (projects.cosmos3.cosmos3 importable, also on the assembled tree) keeps the legacy answers;
# the shadow paths are the runtime only on the standalone shadow tree.
_SHADOW_RUNTIME_PATHS = {
    "projects.cosmos3.cosmos3.configs.base.defaults.activation_checkpointing.ActivationCheckpointingConfig": "cosmos_framework.configs.base.defaults.activation_checkpointing.ActivationCheckpointingConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.compile.CompileConfig": "cosmos_framework.configs.base.defaults.compile.CompileConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.ema.EMAConfig": "cosmos_framework.configs.base.defaults.ema.EMAConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.DiffusionExpertConfig": "cosmos_framework.trainer.pipelines.mot.config.DiffusionExpertConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.FixedStepSamplerConfig": "cosmos_framework.trainer.pipelines.mot.config.FixedStepSamplerConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.HighResolutionConfig": "cosmos_framework.configs.base.defaults.high_resolution.HighResolutionConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.ResolutionCapability": "cosmos_framework.configs.base.defaults.high_resolution.ResolutionCapability",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.LBLConfig": "cosmos_framework.trainer.pipelines.mot.config.LBLConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.OmniMoTModelConfig": "cosmos_framework.trainer.pipelines.mot.config.MoTPipelineConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.RectifiedFlowInferenceConfig": "cosmos_framework.trainer.pipelines.mot.config.RectifiedFlowInferenceConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.RectifiedFlowTrainingConfig": "cosmos_framework.trainer.pipelines.mot.config.RectifiedFlowTrainingConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.CrossViewAttentionMaskConfig": "cosmos_framework.configs.base.defaults.multiview_attention.CrossViewAttentionMaskConfig",
    # Renamed class, kept for saved configs; see _TYPE_ALIASES.
    "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.CrossViewTemporalWindowConfig": "cosmos_framework.configs.base.defaults.multiview_attention.CrossViewTemporalWindowConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.MultiviewAttentionConfig": "cosmos_framework.configs.base.defaults.multiview_attention.MultiviewAttentionConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.MultiviewAttentionMaskConfig": "cosmos_framework.configs.base.defaults.multiview_attention.MultiviewAttentionMaskConfig",
    # Removed class, kept for saved configs; see _TYPE_ALIASES.
    "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.SameViewTemporalWindowConfig": "cosmos_framework.configs.base.defaults.multiview_attention.SameViewTemporalWindowConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.parallelism.ParallelismConfig": "cosmos_framework.configs.base.defaults.parallelism.ParallelismConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.quantization.QuantizationConfig": "cosmos_framework.configs.base.defaults.quantization.QuantizationConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.vlm.PretrainedWeightsConfig": "cosmos_framework.configs.base.defaults.reasoner_schema.PretrainedWeightsConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.vlm.VLMConfig": "cosmos_framework.configs.base.defaults.reasoner_schema.VLMConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.vlm.create_qwen2_tokenizer_with_download": "cosmos_framework.configs.base.defaults.reasoner.create_qwen2_tokenizer_with_download",
    "projects.cosmos3.cosmos3.configs.base.defaults.vlm.create_vlm_config": "cosmos_framework.configs.base.defaults.reasoner.create_vlm_config",
    "projects.cosmos3.cosmos3.configs.simulation.defaults.flex_attention.CausalFlexAttentionConfig": "cosmos_framework.configs.base.defaults.interactive_flex_attention.CausalFlexAttentionConfig",
    "projects.cosmos3.cosmos3.configs.simulation.defaults.flex_attention.CausalFlexAttentionMaskConfig": "cosmos_framework.configs.base.defaults.interactive_flex_attention.CausalFlexAttentionMaskConfig",
    "projects.cosmos3.cosmos3.configs.simulation.defaults.replay_attention.TeacherForcingReplayPolicyConfig": "cosmos_framework.configs.base.defaults.interactive_replay_attention.TeacherForcingReplayPolicyConfig",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Nemotron3DenseVLMoTConfig.from_json_file": "cosmos_framework.model.mot.unified_mot.Nemotron3DenseVLMoTConfig.from_json_file",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Nemotron3DenseVLTextForCausalLM": "cosmos_framework.model.mot.nemotron.Nemotron3DenseVLTextForCausalLM",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Qwen3VLMoTConfig.from_json_file": "cosmos_framework.model.mot.unified_mot.Qwen3VLMoTConfig.from_json_file",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Qwen3VLMoeMoTConfig.from_json_file": "cosmos_framework.model.mot.unified_mot.Qwen3VLMoeMoTConfig.from_json_file",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Qwen3VLMoeTextForCausalLM": "cosmos_framework.model.mot.qwen3_vl_moe.Qwen3VLMoeTextForCausalLM",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Qwen3VLTextForCausalLM": "cosmos_framework.model.mot.qwen3_vl.Qwen3VLTextForCausalLM",
    "projects.cosmos3.cosmos3.models.omni_mot_causal_model.OmniMoTCausalModelConfig": "cosmos_framework.trainer.pipelines.interactive.config.OmniMoTCausalModelConfig",
    "projects.cosmos3.cosmos3.models.utils.load_balancing_stats.LBLConfig": "cosmos_framework.model.common.load_balancing_stats.LBLConfig",
    "projects.cosmos3.cosmos3.models.vlm.qwen3_vl_moe.qwen3_vl_moe.AuxLossFreeLoadBalancingConfig": "cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe.AuxLossFreeLoadBalancingConfig",
    "projects.cosmos3.cosmos3.models.vlm.qwen3_vl_moe.qwen3_vl_moe.CosineRouterConfig": "cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe.CosineRouterConfig",
    "projects.cosmos3.cosmos3.processors.build_processor_lazy": "cosmos_framework.data.reasoner.processors.factory.build_processor_lazy",
    "projects.cosmos3.cosmos3.tokenizers.audio.avae.AVAEInterface": "cosmos_framework.runtime.manifests.tokenizer_avae.AVAEInterface",
    "projects.cosmos3.cosmos3.tokenizers.wan2pt2_vae_4x16x16.Wan2pt2VAEInterface": "cosmos_framework.runtime.manifests.wan2pt2.Wan2pt2VAEInterface",
    "projects.cosmos3.tokenizer.lidar_tokenizer.LidarTokenizerV1Interface": "cosmos_framework.runtime.manifests.lidar_tokenizer.LidarTokenizerV1Interface",
    "projects.cosmos3.tokenizer.lidar_tokenizer.lidar_tokenizer_v0.LidarTokenizerV0Interface": "cosmos_framework.runtime.manifests.lidar_tokenizer_v0.LidarTokenizerV0Interface",
    "projects.cosmos3.tokenizer.lidar_tokenizer.lidar_tokenizer_v1.LidarTokenizerV1Interface": "cosmos_framework.runtime.manifests.lidar_tokenizer_v1.LidarTokenizerV1Interface",
    "projects.cosmos3.tokenizer.lidar_tokenizer.range_projection.LidarRangeProjectionConfig": "cosmos_framework.data.tokenizer.lidar.range_projection.LidarRangeProjectionConfig",
    "projects.cosmos3.tokenizer.radar_tokenizer.radar_tokenizer.RadarTokenizerInterface": "cosmos_framework.runtime.manifests.radar_tokenizer.RadarTokenizerInterface",
}
_SHADOW_TO_CANONICAL = {shadow: canonical for canonical, shadow in _SHADOW_RUNTIME_PATHS.items()}
# 1:1-moved config modules (manifest @module rows): the prefix rule for shadow paths outside the table
_SHADOW_PREFIX_RULES = (
    ("cosmos_framework.configs.base.defaults.", "projects.cosmos3.cosmos3.configs.base.defaults."),
)
_SHADOW_RUNTIME_PROBE = "cosmos_framework.trainer.pipelines.mot.config"


_TARGET_REEXPORTS = {
    "cosmos_framework.configs.base.defaults.reasoner.PretrainedWeightsConfig": "cosmos_framework.configs.base.defaults.reasoner_schema.PretrainedWeightsConfig",
    "cosmos_framework.configs.base.defaults.reasoner.VLMConfig": "cosmos_framework.configs.base.defaults.reasoner_schema.VLMConfig",
    "projects.cosmos3.tokenizer.lidar_tokenizer.LidarTokenizerV0Interface": "projects.cosmos3.tokenizer.lidar_tokenizer.lidar_tokenizer_v0.LidarTokenizerV0Interface",
    "projects.cosmos3.tokenizer.lidar_tokenizer.LidarTokenizerV1Interface": "projects.cosmos3.tokenizer.lidar_tokenizer.lidar_tokenizer_v1.LidarTokenizerV1Interface",
}


def build_public_model_config(model_config: dict[str, Any]) -> dict[str, Any]:
    """Build public HF model metadata from the internal LazyConfig model dict."""

    return _to_public_model_config(model_config)


def restore_model_config_from_public_model_config(model_config: dict[str, Any]) -> dict[str, Any]:
    """Restore the internal LazyConfig model dict from public HF model metadata."""

    return _from_public_model_config(model_config)


def model_config_uses_public_aliases(model_config: Any) -> bool:
    """Return whether a model config uses public aliases."""

    return _has_public_alias(model_config)


def check_exported_model_config_is_current(model_config: Any) -> None:
    """Refuse an exported config that predates the multiview attention rename.

    ``ModelConfig.flex_attention`` became ``multiview_attention``, and the
    ``joint_attn_implementation`` value ``"two_way"`` became ``"multiview"``. An artifact exported
    before that keeps the old pair, and current code reads neither: the stale block is an unknown
    key, so ``multiview_attention`` stays at its default and the decomposed multiview path -- gated
    solely on ``joint_attn_implementation == "multiview"`` -- never runs. The checkpoint loads, the
    video looks plausible, and the attention is not the one the weights were trained with.

    Detection is narrower than it looks, because the obvious signals are both wrong:

    * ``joint_attn_implementation == "two_way"`` is still the DEFAULT and is set by current
      non-multiview recipes, so it means nothing on its own.
    * a ``flex_attention`` key is legitimate on causal configs -- ``OmniMoTCausalModelConfig``
      declares ``flex_attention: CausalFlexAttentionConfig``.

    What is unambiguous is the alias inside that block. ``flex_attention_config`` now names
    ``MultiviewAttentionConfig`` and belongs under ``multiview_attention``; a causal config's block
    carries ``causal_flex_attention_config`` instead. So a ``flex_attention`` key holding
    ``flex_attention_config``, with no ``multiview_attention`` beside it, can only be a pre-rename
    export.
    """
    if not isinstance(model_config, dict):
        return
    config = model_config.get("config")
    if not isinstance(config, dict) or config.get("multiview_attention") is not None:
        return
    stale = config.get("flex_attention")
    if not isinstance(stale, dict):
        return
    marker = stale.get("_target") or stale.get("_target_") or stale.get("_type") or ""
    if not (marker == "flex_attention_config" or marker.endswith("flex_attention.FlexAttentionConfig")):
        return
    raise ValueError(
        "This checkpoint predates the multiview attention rename and cannot run the decomposed "
        "multiview path. Its config carries 'flex_attention' with joint_attn_implementation="
        f"{config.get('joint_attn_implementation')!r}; this version reads 'multiview_attention' "
        "with joint_attn_implementation='multiview'. Loading it would silently fall back to a "
        "different attention implementation than the weights were trained with. Re-export the "
        "checkpoint: a plain 'python3 -m cosmos_framework.tools.export.export_model' is enough, and keeps LiDAR."
    )


def load_model_config_from_hf_config(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Load internal model config from either legacy or public HF config."""

    if "model" in config_dict:
        model_config = config_dict["model"]
        check_exported_model_config_is_current(model_config)
        if model_config_uses_public_aliases(model_config):
            return restore_model_config_from_public_model_config(model_config)
        return model_config
    raise KeyError("HF config must contain 'model'")


def _has_key(obj: Any, key: str) -> bool:
    if isinstance(obj, dict):
        return key in obj or any(_has_key(value, key) for value in obj.values())
    if isinstance(obj, list):
        return any(_has_key(value, key) for value in obj)
    return False


def _has_public_alias(obj: Any) -> bool:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in {_PUBLIC_TARGET_KEY, _CLASS_NAME_KEY, _CONFIG_NAME_KEY}:
                return True
            if key == _PUBLIC_TYPE_KEY and _is_type_alias(value):
                return True
            if _has_public_alias(value):
                return True
    elif isinstance(obj, list):
        return any(_has_public_alias(value) for value in obj)
    return False


def _to_public_model_config(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_to_public_model_config(item) for item in obj]
    if isinstance(obj, dict):
        if obj.get(_TYPE_KEY, obj.get(_TARGET_KEY)) == "projects.cosmos3.cam_uva.model.camera_pose.CameraPoseConfig":
            obj = _convert_cam_uva_camera_pose(obj)
        data = {}
        for key, value in obj.items():
            if key == _TARGET_KEY:
                data[_PUBLIC_TARGET_KEY] = _target_to_alias(value)
            elif key == _TYPE_KEY:
                data[_PUBLIC_TYPE_KEY] = _type_to_alias(value)
            else:
                data[key] = _to_public_model_config(value)
        return data
    if isinstance(obj, str):
        return _to_public_string(obj)
    return copy.deepcopy(obj)


def _from_public_model_config(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_from_public_model_config(item) for item in obj]
    if isinstance(obj, dict):
        data = {}
        for key, value in obj.items():
            if key in {_PUBLIC_TARGET_KEY, _CLASS_NAME_KEY}:
                data[_TARGET_KEY] = _alias_to_runtime_target(value)
            elif key == _CONFIG_NAME_KEY or (key == _PUBLIC_TYPE_KEY and _is_type_alias(value)):
                data[_TYPE_KEY] = _alias_to_runtime_type(value)
            else:
                data[key] = _from_public_model_config(value)
        return data
    if isinstance(obj, str):
        return _from_public_string(obj)
    return copy.deepcopy(obj)


def _target_to_alias(target: Any) -> str:
    if not isinstance(target, str):
        raise TypeError(f"Expected target path string, got {type(target)}")
    canonical = _canonicalize_module_path(target)
    if canonical == _ALIAS_TARGETS["lidar_tokenizer_v0_interface"]:
        raise ValueError(
            "Cannot publicly export LidarTokenizerV0Interface: the V0 implementation and its dependencies "
            "are not included in the released package. Export a checkpoint using LidarTokenizerV1Interface instead."
        )
    try:
        return _TARGET_ALIASES[canonical]
    except KeyError as exc:
        raise ValueError(f"No public alias registered for target path: {target}") from exc


def _type_to_alias(tp: Any) -> str:
    if not isinstance(tp, str):
        raise TypeError(f"Expected type path string, got {type(tp)}")
    if _is_type_alias(tp):
        return tp
    canonical = _canonicalize_module_path(tp)
    try:
        return _TYPE_ALIASES[canonical]
    except KeyError as exc:
        raise ValueError(f"No public alias registered for type path: {tp}") from exc


def _alias_to_runtime_target(alias: Any) -> str:
    if not isinstance(alias, str):
        raise TypeError(f"Expected target alias string, got {type(alias)}")
    try:
        return _runtime_module_path(_ALIAS_TARGETS[alias])
    except KeyError as exc:
        raise ValueError(f"Unknown Cosmos target alias: {alias}") from exc


def _alias_to_runtime_type(alias: Any) -> str:
    if not isinstance(alias, str):
        raise TypeError(f"Expected type alias string, got {type(alias)}")
    try:
        return _runtime_module_path(_ALIAS_TYPES[alias])
    except KeyError as exc:
        raise ValueError(f"Unknown Cosmos type alias: {alias}") from exc


def _is_type_alias(value: Any) -> bool:
    return isinstance(value, str) and value in _ALIAS_TYPES


def _canonicalize_module_path(path: str) -> str:
    path = _TARGET_REEXPORTS.get(path, path)
    if path in _SHADOW_TO_CANONICAL:  # G2a: shadow runtime
        return _SHADOW_TO_CANONICAL[path]
    if path in _TYPE_ALIASES:
        return path
    for old, new in _SHADOW_PREFIX_RULES:
        if path.startswith(old):
            # Not final: the i4 tree renamed defaults/vlm -> defaults/reasoner after the alias table was written, and a
            # config the framework trainer saved spells the shadow reasoner path. The rename rules below map it onto
            # the vlm key the table carries.
            path = new + path[len(old) :]
            break
    replacements = (
        # vlm → reasoner rename (upstream i4). Longer/more-specific rules first
        # so the reasoner subtree isn't shadowed by the general vfm rules below.
        (
            "projects.cosmos3.cosmos3.configs.base.defaults.reasoner.",
            "projects.cosmos3.cosmos3.configs.base.defaults.vlm.",
        ),
        ("projects.cosmos3.cosmos3.configs.base.reasoner.", "projects.cosmos3.cosmos3.configs.base.vlm."),
        ("projects.cosmos3.cosmos3.models.reasoner.", "projects.cosmos3.cosmos3.models.vlm."),
        ("projects.cosmos3.cosmos3.datasets.reasoner.", "projects.cosmos3.cosmos3.datasets.vlm."),
        (
            "projects.cosmos3.cosmos3.datasets.augmentors.reasoner.",
            "projects.cosmos3.cosmos3.datasets.augmentors.vlm.",
        ),
        ("projects.cosmos3.cosmos3.utils.reasoner.", "projects.cosmos3.cosmos3.utils.vlm."),
        ("cosmos_framework.configs.base.defaults.reasoner.", "projects.cosmos3.cosmos3.configs.base.defaults.vlm."),
        ("cosmos_framework.configs.base.reasoner.", "projects.cosmos3.cosmos3.configs.base.vlm."),
        ("cosmos_framework.model.generator.reasoner.", "projects.cosmos3.cosmos3.models.vlm."),
        ("cosmos_framework.data.generator.reasoner.", "projects.cosmos3.cosmos3.datasets.vlm."),
        ("cosmos_framework.data.generator.augmentors.reasoner.", "projects.cosmos3.cosmos3.datasets.augmentors.vlm."),
        ("cosmos_framework.utils.generator.reasoner.", "projects.cosmos3.cosmos3.utils.vlm."),
        ("cosmos3._src.vfm.", "projects.cosmos3.cosmos3."),
        *_INTERACTIVE_CONFIG_REVERSE_RULES,
        ("cosmos_framework.configs.base.", "projects.cosmos3.cosmos3.configs.base."),
        # The LiDAR tokenizer lives under projects/cosmos3/tokenizer/. Listed before the general tokenizers rule,
        # which shares its prefix and would otherwise capture the lidar subtree.
        ("cosmos_framework.model.generator.tokenizers.lidar.", "projects.cosmos3.tokenizer.lidar_tokenizer."),
        ("cosmos_framework.model.generator.tokenizers.", "projects.cosmos3.cosmos3.tokenizers."),
        ("cosmos_framework.model.generator.diffusion.", "projects.cosmos3.cosmos3.diffusion."),
        ("cosmos_framework.model.generator.", "projects.cosmos3.cosmos3.models."),
        ("cosmos_framework.data.generator.processors.", "projects.cosmos3.cosmos3.processors."),
        # The LiDAR tokenizer lives under projects/cosmos3/tokenizer/. Listed before the general tokenizers rule,
        # which shares its prefix and would otherwise capture the lidar subtree.
        ("cosmos.model.vfm.tokenizers.lidar.", "projects.cosmos3.tokenizer.lidar_tokenizer."),
        ("cosmos.model.vfm.tokenizers.", "projects.cosmos3.cosmos3.tokenizers."),
        ("cosmos.model.vfm.diffusion.", "projects.cosmos3.cosmos3.diffusion."),
        ("cosmos.model.vfm.", "projects.cosmos3.cosmos3.models."),
        ("cosmos.configs.base.", "projects.cosmos3.cosmos3.configs.base."),
    )
    for old, new in replacements:
        if path.startswith(old):
            return new + path[len(old) :]
    return path


def _runtime_module_path(canonical_path: str) -> str:
    if _module_exists("projects.cosmos3.cosmos3"):
        return _replace_i4_module_prefix(canonical_path)
    if _module_exists(_SHADOW_RUNTIME_PROBE):  # G2a: the standalone shadow tree (the i4 tree keeps the legacy answer)
        return _SHADOW_RUNTIME_PATHS.get(canonical_path, canonical_path)
    if _module_exists("cosmos_framework.model.generator"):
        return _replace_vfm_module_prefix(canonical_path, package="cosmos_framework")
    if _module_exists("cosmos.model.vfm"):
        return _replace_vfm_module_prefix(canonical_path, package="cosmos")
    if _module_exists("cosmos3._src.vfm"):
        return canonical_path.replace("projects.cosmos3.cosmos3.", "cosmos3._src.vfm.", 1)
    return canonical_path


def _replace_i4_module_prefix(canonical_path: str) -> str:
    replacements = (
        (
            "projects.cosmos3.cosmos3.configs.base.defaults.vlm.",
            "projects.cosmos3.cosmos3.configs.base.defaults.reasoner.",
        ),
        ("projects.cosmos3.cosmos3.configs.base.vlm.", "projects.cosmos3.cosmos3.configs.base.reasoner."),
        ("projects.cosmos3.cosmos3.models.vlm.", "projects.cosmos3.cosmos3.models.reasoner."),
        (
            "projects.cosmos3.cosmos3.datasets.augmentors.vlm.",
            "projects.cosmos3.cosmos3.datasets.augmentors.reasoner.",
        ),
        ("projects.cosmos3.cosmos3.datasets.vlm.", "projects.cosmos3.cosmos3.datasets.reasoner."),
        ("projects.cosmos3.cosmos3.utils.vlm.", "projects.cosmos3.cosmos3.utils.reasoner."),
    )
    for old, new in replacements:
        if canonical_path.startswith(old):
            return new + canonical_path[len(old) :]
    return canonical_path


def _replace_vfm_module_prefix(canonical_path: str, *, package: str) -> str:
    replacements = (
        # vlm → reasoner (upstream rename). MUST precede the general vfm rules
        # so the specific vlm→reasoner subtree isn't shadowed by them.
        ("projects.cosmos3.cosmos3.configs.base.defaults.vlm.", f"{package}.configs.base.defaults.reasoner."),
        ("projects.cosmos3.cosmos3.configs.base.vlm.", f"{package}.configs.base.reasoner."),
        ("projects.cosmos3.cosmos3.models.vlm.", f"{package}.model.generator.reasoner."),
        ("projects.cosmos3.cosmos3.datasets.vlm.", f"{package}.data.generator.reasoner."),
        ("projects.cosmos3.cosmos3.datasets.augmentors.vlm.", f"{package}.data.generator.augmentors.reasoner."),
        ("projects.cosmos3.cosmos3.utils.vlm.", f"{package}.utils.generator.reasoner."),
        *(
            (
                f"projects.cosmos3.cosmos3.configs.simulation.defaults.{internal}.",
                f"{package}.configs.base.defaults.{released}.",
            )
            for internal, released in _INTERACTIVE_RELEASED_CONFIG_MODULES
        ),
        ("projects.cosmos3.cosmos3.configs.base.", f"{package}.configs.base."),
        ("projects.cosmos3.cosmos3.models.", f"{package}.model.generator."),
        # Reverse of the rule above: without this the lidar aliases resolve to a projects.* path
        # that does not exist in cosmos-framework, so a camera+LiDAR checkpoint cannot load.
        ("projects.cosmos3.tokenizer.lidar_tokenizer.", f"{package}.model.generator.tokenizers.lidar."),
        ("projects.cosmos3.cosmos3.tokenizers.", f"{package}.model.generator.tokenizers."),
        ("projects.cosmos3.cosmos3.diffusion.", f"{package}.model.generator.diffusion."),
        ("projects.cosmos3.cosmos3.processors.", f"{package}.data.generator.processors."),
        ("projects.cosmos3.cosmos3.datasets.", f"{package}.data.generator."),
        ("projects.cosmos3.cosmos3.scripts.action.", f"{package}.data.generator.action_scripts."),
        ("projects.cosmos3.cosmos3.utils.", f"{package}.utils.generator."),
    )
    for old, new in replacements:
        if canonical_path.startswith(old):
            return new + canonical_path[len(old) :]
    return canonical_path


def _to_public_string(value: str) -> str:
    if value.startswith(_FRAMEWORK_REASONER_CONFIG_PREFIX) and value.endswith(".json"):
        return _PUBLIC_VFM_URI_PREFIX + "models/vlm/" + value.removeprefix(_FRAMEWORK_REASONER_CONFIG_PREFIX)
    i4_value = _public_string_from_i4_file_prefix(value)
    if i4_value is not None:
        return i4_value
    shadow_value = _public_string_from_shadow_file_prefix(value)
    if shadow_value is not None:
        return shadow_value
    for prefix in ("projects/cosmos3/cosmos3/", "cosmos3/_src/vfm/"):
        if value.startswith(prefix):
            return _PUBLIC_VFM_URI_PREFIX + value[len(prefix) :]
    for package in ("cosmos_framework", "cosmos"):
        public_value = _public_string_from_runtime_file_prefix(value, package=package)
        if public_value is not None:
            return public_value
    return value


def _public_string_from_i4_file_prefix(value: str) -> str | None:
    replacements = (
        ("projects/cosmos3/cosmos3/configs/base/defaults/reasoner/", "configs/base/defaults/vlm/"),
        ("projects/cosmos3/cosmos3/configs/base/reasoner/", "configs/base/vlm/"),
        ("projects/cosmos3/cosmos3/models/reasoner/", "models/vlm/"),
        ("projects/cosmos3/cosmos3/datasets/augmentors/reasoner/", "datasets/augmentors/vlm/"),
        ("projects/cosmos3/cosmos3/datasets/reasoner/", "datasets/vlm/"),
        ("projects/cosmos3/cosmos3/utils/reasoner/", "utils/vlm/"),
    )
    for old, new in replacements:
        if value.startswith(old):
            return _PUBLIC_VFM_URI_PREFIX + new + value[len(old) :]
    return None


def _public_string_from_runtime_file_prefix(value: str, *, package: str) -> str | None:
    replacements = (
        # reasoner → vlm (inverse of the upstream rename). MUST precede the
        # general vfm rules so the reasoner subtree isn't shadowed by them.
        # Mirrors the module-path rules in ``_canonicalize_module_path``.
        (f"{package}/configs/base/defaults/reasoner/", "configs/base/defaults/vlm/"),
        (f"{package}/configs/base/reasoner/", "configs/base/vlm/"),
        (f"{package}/model/generator/reasoner/", "models/vlm/"),
        (f"{package}/data/generator/augmentors/reasoner/", "datasets/augmentors/vlm/"),
        (f"{package}/data/generator/reasoner/", "datasets/vlm/"),
        (f"{package}/utils/generator/reasoner/", "utils/vlm/"),
        (f"{package}/configs/base/", "configs/base/"),
        (f"{package}/model/generator/tokenizers/", "tokenizers/"),
        (f"{package}/model/generator/diffusion/", "diffusion/"),
        (f"{package}/model/generator/", "models/"),
        (f"{package}/data/generator/processors/", "processors/"),
        (f"{package}/data/generator/action_scripts/", "scripts/action/"),
        (f"{package}/data/generator/", "datasets/"),
        (f"{package}/utils/generator/", "utils/"),
    )
    for old, new in replacements:
        if value.startswith(old):
            return _PUBLIC_VFM_URI_PREFIX + new + value[len(old) :]
    return None


def _from_public_string(value: str) -> str:
    if not value.startswith(_PUBLIC_VFM_URI_PREFIX):
        return value
    suffix = value[len(_PUBLIC_VFM_URI_PREFIX) :]
    if _module_exists("projects.cosmos3.cosmos3"):
        return _replace_i4_file_prefix(suffix)
    if _module_exists(_SHADOW_RUNTIME_PROBE):  # G2a: the standalone shadow tree (the i4 tree keeps the legacy answer)
        return _replace_shadow_file_prefix(suffix)
    if _module_exists("cosmos_framework.model.generator"):
        return _replace_vfm_file_prefix(suffix, package="cosmos_framework")
    if _module_exists("cosmos.model.vfm"):
        return _replace_vfm_file_prefix(suffix, package="cosmos")
    if _module_exists("cosmos3._src.vfm"):
        return f"cosmos3/_src/vfm/{suffix}"
    return f"projects/cosmos3/cosmos3/{suffix}"


def _replace_i4_file_prefix(suffix: str) -> str:
    replacements = (
        ("configs/base/defaults/vlm/", "projects/cosmos3/cosmos3/configs/base/defaults/reasoner/"),
        ("configs/base/vlm/", "projects/cosmos3/cosmos3/configs/base/reasoner/"),
        ("models/vlm/", "projects/cosmos3/cosmos3/models/reasoner/"),
        ("datasets/augmentors/vlm/", "projects/cosmos3/cosmos3/datasets/augmentors/reasoner/"),
        ("datasets/vlm/", "projects/cosmos3/cosmos3/datasets/reasoner/"),
        ("utils/vlm/", "projects/cosmos3/cosmos3/utils/reasoner/"),
    )
    for old, new in replacements:
        if suffix.startswith(old):
            return new + suffix[len(old) :]
    return f"projects/cosmos3/cosmos3/{suffix}"


# The shipped reasoner resources on the shadow tree (manifest rows models/reasoner/<family>/configs/*.json ->
# model/reasoner/<family>/configs/, M-1.20); source_model._REASONER_RESOURCE_PREFIXES accepts the restored path. The shadow
# tree ships no other legacy file tree, so every other public file string keeps the legacy answer.
_SHADOW_FILE_PREFIX_RULES = (
    ("models/vlm/", "cosmos_framework/model/reasoner/"),
    ("models/reasoner/", "cosmos_framework/model/reasoner/"),
)


def _replace_shadow_file_prefix(suffix: str) -> str:
    for old, new in _SHADOW_FILE_PREFIX_RULES:
        if suffix.startswith(old):
            return new + suffix[len(old) :]
    return _replace_i4_file_prefix(suffix)


def _public_string_from_shadow_file_prefix(value: str) -> str | None:
    public, shadow = _SHADOW_FILE_PREFIX_RULES[0]
    if value.startswith(shadow):
        return _PUBLIC_VFM_URI_PREFIX + public + value[len(shadow) :]
    return None


def _replace_vfm_file_prefix(suffix: str, *, package: str) -> str:
    replacements = (
        # vlm → reasoner (upstream rename). MUST precede the general vfm rules
        # so the specific vlm→reasoner subtree isn't shadowed by them. Mirrors
        # the module-path rules in ``_replace_vfm_module_prefix``.
        ("configs/base/defaults/vlm/", f"{package}/configs/base/defaults/reasoner/"),
        ("configs/base/vlm/", f"{package}/configs/base/reasoner/"),
        ("models/vlm/", f"{package}/model/generator/reasoner/"),
        ("datasets/augmentors/vlm/", f"{package}/data/generator/augmentors/reasoner/"),
        ("datasets/vlm/", f"{package}/data/generator/reasoner/"),
        ("utils/vlm/", f"{package}/utils/generator/reasoner/"),
        ("configs/base/", f"{package}/configs/base/"),
        ("models/", f"{package}/model/generator/"),
        ("tokenizers/", f"{package}/model/generator/tokenizers/"),
        ("diffusion/", f"{package}/model/generator/diffusion/"),
        ("processors/", f"{package}/data/generator/processors/"),
        ("datasets/", f"{package}/data/generator/"),
        ("scripts/action/", f"{package}/data/generator/action_scripts/"),
        ("utils/", f"{package}/utils/generator/"),
    )
    for old, new in replacements:
        if suffix.startswith(old):
            return new + suffix[len(old) :]
    return f"{package}/_vfm_unmapped/{suffix}"


def _module_exists(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ImportError:  # a missing parent package, or a root the import boundary refuses (testing/import_boundary.py)
        return False


def strip_internal_context_parallel(config: dict[str, Any]) -> None:
    """Remove the training CP strategy, which is absent from the public ParallelismConfig."""
    parallelism = config.get("parallelism")
    if isinstance(parallelism, dict):
        parallelism.pop("context_parallel", None)


def build_public_export_model_config(model_dict: dict[str, Any]) -> dict[str, Any]:
    """Remove unsupported internal-only settings before building the public config."""
    public_model_dict = copy.deepcopy(model_dict)
    public_model_dict.pop("executor_config", None)
    config = public_model_dict.get("config", {})
    strip_internal_context_parallel(config)
    quantization = config.pop("quantization", None)
    if quantization is not None:
        quantization_values = {key: value for key, value in quantization.items() if key not in {"_type", "_target_"}}
        if quantization_values.get("_target") == "quantization_config":
            del quantization_values["_target"]
        disabled_quantization = {
            "exclude_regex": [],
            "include_regex": [],
            "method": None,
            "modelopt_fp8_checkpoint_path": None,
            "modelopt_fp8_target_fqns": [],
            "mixed_precision_first_steps": 0,
            "mixed_precision_last_steps": 0,
        }
        # ``fp8_granularity`` is inert when quantization is disabled (method=None),
        # and the mixed-precision policy/cache selectors are inert while
        # first/last steps are 0; ignore them so a disabled config still matches.
        # Keys absent from an older checkpoint's config are tolerated; unknown
        # extra keys are not.
        inert_keys = {"fp8_granularity", "mixed_precision_reasoner_policy", "mixed_precision_w8a16_cache"}
        comparable = {key: value for key, value in quantization_values.items() if key not in inert_keys}
        if any(
            key not in disabled_quantization or value != disabled_quantization[key] for key, value in comparable.items()
        ):
            raise ValueError(
                "Cannot export an enabled or non-default internal quantization config to the public Cosmos3 schema: "
                f"{quantization_values}"
            )
    return build_public_model_config(public_model_dict)


def _convert_cam_uva_camera_pose(pose: dict[str, Any]) -> dict[str, Any]:
    """Only export CAM UVA poses representable by the framework's fixed rotary geometry."""
    method = pose.get("method", "cape_last_half")
    if method not in ("none", "rotary_cape"):
        raise ValueError(f"Unsupported CAM UVA camera pose method {method!r}.")
    if method == "rotary_cape":
        from cosmos_framework.model.mot.attention.pose_rotary_cape import (
            ROTARY_CAPE_ROTATION_START,
            ROTARY_CAPE_SCALE,
            ROTARY_CAPE_THETA,
            ROTARY_CAPE_TRANSLATION_START,
        )

        for key, expected in (
            ("translation_start_freq_idx", ROTARY_CAPE_TRANSLATION_START),
            ("rotation_start_freq_idx", ROTARY_CAPE_ROTATION_START),
            ("translation_3d_rope_scale", ROTARY_CAPE_SCALE),
            ("translation_3d_rope_theta", ROTARY_CAPE_THETA),
        ):
            if pose.get(key, expected) != expected:
                raise ValueError(f"Unsupported CAM UVA {key}={pose[key]!r}. Expected {expected}.")
    return {
        _TYPE_KEY if _TYPE_KEY in pose else _TARGET_KEY: _ALIAS_TYPES["camera_pose_config"],
        "method": method,
        "single_view_mrope": pose.get("single_view_mrope", False),
    }
