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

"""Supported legacy configuration identities and their canonical framework owners.

The legacy entries (``projects/cosmos3/cosmos3/configs/base/config.py`` MODULE configs, their saved ``config.yaml``
documents and the sibling interactive/simulation configs) stay unchanged and keep composing on the frozen tree for
legacy applications. The inference route composes on the framework only: every supported legacy identity is
translated to its framework owner BEFORE composition (experiment selection and overrides are untouched), so no
``projects.cosmos3.cosmos3`` module is imported on the route. Unsupported legacy identities are refused loudly
instead of resolving the frozen class.

The identity table is explicit: the MODULE paths the route accepts, and every ``_type`` / ``_target_`` a legacy
saved config carries for the supported model families (recorded from legacy ``save_config`` documents). The
framework twin of each entry is verified by ``legacy_identities_test.py`` with the frozen roots forbidden.
"""

from __future__ import annotations

import importlib.util
from typing import Any

LEGACY_ROOT = "projects.cosmos3.cosmos3."
FRAMEWORK_ROOT = "cosmos_framework."

# Supported legacy MODULE configs -> the framework module that registers the same experiments.
LEGACY_CONFIG_FILES: dict[str, str] = {
    "projects/cosmos3/cosmos3/configs/base/config.py": "cosmos_framework/configs/base/config.py",
    "projects/cosmos3/interactive/configs/config.py": "cosmos_framework/configs/base/experiment/interactive/config.py",
    "projects/cosmos3/cosmos3/configs/simulation/config.py": "cosmos_framework/configs/base/experiment/interactive/config.py",
}

# Supported legacy ``_type`` / ``_target_`` identities -> framework owners (saved-config vocabulary).
LEGACY_TARGETS: dict[str, str] = {
    "projects.cosmos3.cosmos3.callbacks.compile_tokenizer.CompileTokenizer": "cosmos_framework.callbacks.compile_tokenizer.CompileTokenizer",
    "projects.cosmos3.cosmos3.callbacks.dataloading_monitor.DetailedDataLoadingSpeedMonitor": "cosmos_framework.callbacks.dataloading_monitor.DetailedDataLoadingSpeedMonitor",
    "projects.cosmos3.cosmos3.callbacks.device_monitor.DeviceMonitor": "cosmos_framework.callbacks.device_monitor.DeviceMonitor",
    "projects.cosmos3.cosmos3.callbacks.every_n_draw_sample.EveryNDrawSample": "cosmos_framework.callbacks.every_n_draw_sample.EveryNDrawSample",
    "projects.cosmos3.cosmos3.callbacks.expert_heatmap.ExpertHeatmap": "cosmos_framework.callbacks.expert_heatmap.ExpertHeatmap",
    "projects.cosmos3.cosmos3.callbacks.grad_clip.GradClip": "cosmos_framework.callbacks.grad_clip.GradClip",
    "projects.cosmos3.cosmos3.callbacks.heart_beat.HeartBeat": "cosmos_framework.callbacks.heart_beat.HeartBeat",
    "projects.cosmos3.cosmos3.callbacks.iter_speed.IterSpeed": "cosmos_framework.callbacks.iter_speed.IterSpeed",
    "projects.cosmos3.cosmos3.callbacks.load_pretrained.LoadPretrained": "cosmos_framework.callbacks.load_pretrained.LoadPretrained",
    "projects.cosmos3.cosmos3.callbacks.mfu.MFUCallback": "cosmos_framework.callbacks.mfu.MFUCallback",
    "projects.cosmos3.cosmos3.callbacks.moe_specialization_callback.MoERouterGeometryCallback": "cosmos_framework.callbacks.moe_specialization_callback.MoERouterGeometryCallback",
    "projects.cosmos3.cosmos3.callbacks.moe_specialization_callback.MoESpecializationCallback": "cosmos_framework.callbacks.moe_specialization_callback.MoESpecializationCallback",
    "projects.cosmos3.cosmos3.callbacks.moe_stability_callback.MoEStabilityCallback": "cosmos_framework.callbacks.moe_stability_callback.MoEStabilityCallback",
    "projects.cosmos3.cosmos3.callbacks.norm_monitor.NormMonitor": "cosmos_framework.callbacks.norm_monitor.NormMonitor",
    "projects.cosmos3.cosmos3.callbacks.ofu.OFUCallback": "cosmos_framework.callbacks.ofu.OFUCallback",
    "projects.cosmos3.cosmos3.callbacks.packing_budget_monitor.PackingBudgetMonitor": "cosmos_framework.callbacks.packing_budget_monitor.PackingBudgetMonitor",
    "projects.cosmos3.cosmos3.callbacks.packing_stats_monitor.PackingStatsMonitor": "cosmos_framework.callbacks.packing_stats_monitor.PackingStatsMonitor",
    "projects.cosmos3.cosmos3.callbacks.param_count.ParamCount": "cosmos_framework.callbacks.param_count.ParamCount",
    "projects.cosmos3.cosmos3.callbacks.parameter_geometry_callback.ParameterGeometryCallback": "cosmos_framework.callbacks.parameter_geometry_callback.ParameterGeometryCallback",
    "projects.cosmos3.cosmos3.callbacks.per_stream_timing.PerStreamTiming": "cosmos_framework.callbacks.per_stream_timing.PerStreamTiming",
    "projects.cosmos3.cosmos3.callbacks.sampled_media_recorder.SampledMediaRecorder": "cosmos_framework.callbacks.sampled_media_recorder.SampledMediaRecorder",
    "projects.cosmos3.cosmos3.callbacks.sequence_packing_padding.SequencePackingPadding": "cosmos_framework.callbacks.sequence_packing_padding.SequencePackingPadding",
    "projects.cosmos3.cosmos3.callbacks.sigma_loss_analysis.SigmaLossAnalysis": "cosmos_framework.callbacks.sigma_loss_analysis.SigmaLossAnalysis",
    "projects.cosmos3.cosmos3.callbacks.skip_nan_step.SkipNaNStep": "cosmos_framework.callbacks.skip_nan_step.SkipNaNStep",
    "projects.cosmos3.cosmos3.callbacks.training_stats.TrainingStatsCallback": "cosmos_framework.callbacks.training_stats.TrainingStatsCallback",
    "projects.cosmos3.cosmos3.callbacks.wall_clock_checkpoint.WallClockCheckpoint": "cosmos_framework.callbacks.wall_clock_checkpoint.WallClockCheckpoint",
    "projects.cosmos3.cosmos3.callbacks.wandb_log.WandbCallback": "cosmos_framework.callbacks.wandb_log.WandbCallback",
    "projects.cosmos3.cosmos3.callbacks.wandb_log_eval.WandbCallback": "cosmos_framework.callbacks.wandb_log_eval.WandbCallback",
    "projects.cosmos3.cosmos3.checkpointer.dcp.DistributedCheckpointer": "cosmos_framework.checkpoint.dcp.DistributedCheckpointer",
    "projects.cosmos3.cosmos3.configs.base.config.Config": "cosmos_framework.configs.base.config.Cosmos3Config",
    "projects.cosmos3.cosmos3.configs.base.defaults.activation_checkpointing.ActivationCheckpointingConfig": "cosmos_framework.configs.base.defaults.activation_checkpointing.ActivationCheckpointingConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.cluster.ClusterConfig": "cosmos_framework.configs.base.defaults.cluster.ClusterConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.compile.CompileConfig": "cosmos_framework.configs.base.defaults.compile.CompileConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.ema.EMAConfig": "cosmos_framework.configs.base.defaults.ema.EMAConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.DiffusionExpertConfig": "cosmos_framework.trainer.pipelines.mot.config.DiffusionExpertConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.FixedStepSamplerConfig": "cosmos_framework.trainer.pipelines.mot.config.FixedStepSamplerConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.HighResolutionConfig": "cosmos_framework.configs.base.defaults.high_resolution.HighResolutionConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.OmniMoTModelConfig": "cosmos_framework.trainer.pipelines.mot.config.MoTPipelineConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.RectifiedFlowInferenceConfig": "cosmos_framework.trainer.pipelines.mot.config.RectifiedFlowInferenceConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.RectifiedFlowTrainingConfig": "cosmos_framework.trainer.pipelines.mot.config.RectifiedFlowTrainingConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.model_config.ResolutionCapability": "cosmos_framework.configs.base.defaults.high_resolution.ResolutionCapability",
    "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.CrossViewAttentionMaskConfig": "cosmos_framework.configs.base.defaults.multiview_attention.CrossViewAttentionMaskConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.MultiviewAttentionConfig": "cosmos_framework.configs.base.defaults.multiview_attention.MultiviewAttentionConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.MultiviewAttentionMaskConfig": "cosmos_framework.configs.base.defaults.multiview_attention.MultiviewAttentionMaskConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.parallelism.ParallelismConfig": "cosmos_framework.configs.base.defaults.parallelism.ParallelismConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.quantization.QuantizationConfig": "cosmos_framework.configs.base.defaults.quantization.QuantizationConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.reasoner.PretrainedWeightsConfig": "cosmos_framework.configs.base.defaults.reasoner_schema.PretrainedWeightsConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.reasoner.VLMConfig": "cosmos_framework.configs.base.defaults.reasoner_schema.VLMConfig",
    "projects.cosmos3.cosmos3.configs.base.defaults.reasoner.create_qwen2_tokenizer_with_download": "cosmos_framework.configs.base.defaults.reasoner.create_qwen2_tokenizer_with_download",
    "projects.cosmos3.cosmos3.configs.base.defaults.reasoner.create_vlm_config": "cosmos_framework.configs.base.defaults.reasoner.create_vlm_config",
    "projects.cosmos3.cosmos3.configs.simulation.defaults.flex_attention.CausalFlexAttentionConfig": "cosmos_framework.configs.base.defaults.interactive_flex_attention.CausalFlexAttentionConfig",
    "projects.cosmos3.cosmos3.configs.simulation.defaults.flex_attention.CausalFlexAttentionMaskConfig": "cosmos_framework.configs.base.defaults.interactive_flex_attention.CausalFlexAttentionMaskConfig",
    "projects.cosmos3.cosmos3.configs.simulation.defaults.replay_attention.TeacherForcingReplayPolicyConfig": "cosmos_framework.configs.base.defaults.interactive_replay_attention.TeacherForcingReplayPolicyConfig",
    "projects.cosmos3.cosmos3.datasets.action.dataloaders.InfiniteDataLoader": "cosmos_framework.datasets.generator.action.dataloaders.InfiniteDataLoader",
    "projects.cosmos3.cosmos3.datasets.action.unified_dataset.dataset_entry": "cosmos_framework.datasets.generator.action.unified_dataset.dataset_entry",
    "projects.cosmos3.cosmos3.datasets.action.unified_dataset.wrap_dataset": "cosmos_framework.datasets.generator.action.unified_dataset.wrap_dataset",
    "projects.cosmos3.cosmos3.datasets.action.yam_dataset.XDOFYAMDataset": "cosmos_framework.datasets.generator.action.yam_dataset.XDOFYAMDataset",
    "projects.cosmos3.cosmos3.datasets.joint_dataloader.IterativeJointDataLoader": "cosmos_framework.datasets.generator.joint_dataloader.IterativeJointDataLoader",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Nemotron3DenseVLMoTConfig.from_json_file": "cosmos_framework.model.mot.unified_mot.Nemotron3DenseVLMoTConfig.from_json_file",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Nemotron3DenseVLTextForCausalLM": "cosmos_framework.model.mot.nemotron.Nemotron3DenseVLTextForCausalLM",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Qwen3VLMoTConfig.from_json_file": "cosmos_framework.model.mot.unified_mot.Qwen3VLMoTConfig.from_json_file",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Qwen3VLMoeMoTConfig.from_json_file": "cosmos_framework.model.mot.unified_mot.Qwen3VLMoeMoTConfig.from_json_file",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Qwen3VLMoeTextForCausalLM": "cosmos_framework.model.mot.qwen3_vl_moe.Qwen3VLMoeTextForCausalLM",
    "projects.cosmos3.cosmos3.models.mot.unified_mot.Qwen3VLTextForCausalLM": "cosmos_framework.model.mot.qwen3_vl.Qwen3VLTextForCausalLM",
    "projects.cosmos3.cosmos3.models.omni_mot_model.OmniMoTModel": "cosmos_framework.trainer.pipelines.mot.pipeline.MoTPipeline",
    "projects.cosmos3.cosmos3.models.reasoner.qwen3_vl_moe.qwen3_vl_moe.AuxLossFreeLoadBalancingConfig": "cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe.AuxLossFreeLoadBalancingConfig",
    "projects.cosmos3.cosmos3.models.reasoner.qwen3_vl_moe.qwen3_vl_moe.CosineRouterConfig": "cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe.CosineRouterConfig",
    "projects.cosmos3.cosmos3.models.utils.load_balancing_stats.LBLConfig": "cosmos_framework.model.common.load_balancing_stats.LBLConfig",
    "projects.cosmos3.cosmos3.processors.build_processor_lazy": "cosmos_framework.data.reasoner.processors.factory.build_processor_lazy",
    "projects.cosmos3.cosmos3.tokenizers.audio.avae.AVAEInterface": "cosmos_framework.runtime.manifests.tokenizer_avae.AVAEInterface",
    "projects.cosmos3.cosmos3.tokenizers.wan2pt2_vae_4x16x16.Wan2pt2VAEInterface": "cosmos_framework.runtime.manifests.wan2pt2.Wan2pt2VAEInterface",
    "projects.cosmos3.cosmos3.utils.optimizer.build_lr_scheduler": "cosmos_framework.trainer.optimization.optimizer_factory.build_lr_scheduler",
    "projects.cosmos3.cosmos3.utils.optimizer.build_optimizer": "cosmos_framework.trainer.optimization.optimizer_factory.build_optimizer",
    "projects.cosmos3.tokenizer.lidar_tokenizer.LidarTokenizerV1Interface": "cosmos_framework.runtime.manifests.lidar_tokenizer.LidarTokenizerV1Interface",
    "projects.cosmos3.tokenizer.lidar_tokenizer.range_projection.LidarRangeProjectionConfig": "cosmos_framework.data.tokenizer.lidar.range_projection.LidarRangeProjectionConfig",
}

# Legacy dataset owners moved under the framework's generator tree as a block (item 2 of the review shares this rule).
_PREFIX_RULES: tuple[tuple[str, str], ...] = ((LEGACY_ROOT + "datasets.", FRAMEWORK_ROOT + "datasets.generator."),)

_FROZEN_PREFIXES: tuple[str, ...] = (
    LEGACY_ROOT,
    "projects.cosmos3.interactive.",
    "projects.cosmos3.tokenizer.",
    "projects.cosmos3.vlm.",
    "projects.cosmos3.utils.",
)


class UnsupportedLegacyIdentityError(ValueError):
    """A frozen-root identity the route does not translate."""


def _module_exists(dotted: str) -> bool:
    """True when the module of *dotted* (everything but the last component) is importable.

    Prefix-rule identities are ``module.Attribute``; the attribute itself is resolved at instantiation.
    ``Class.method`` identities live in the explicit table.
    """
    module = ".".join(dotted.split(".")[:-1])
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def is_frozen_identity(dotted: str) -> bool:
    return any(dotted == prefix[:-1] or dotted.startswith(prefix) for prefix in _FROZEN_PREFIXES)


def config_module_name(config_file: str) -> str:
    """The module name ``get_config_module`` derives from a MODULE spelling (``a/b/c.py``, ``a.b.c.py`` or ``a.b.c``)."""
    name = str(config_file)
    if name.endswith(".py"):
        name = name[: -len(".py")]
    return name.replace("/", ".")


_LEGACY_CONFIG_MODULES: dict[str, str] = {
    config_module_name(legacy): framework for legacy, framework in LEGACY_CONFIG_FILES.items()
}


def translate_config_file(config_file: str) -> str:
    """Map a supported legacy MODULE (any accepted spelling) to the framework module path.

    Non-legacy MODULE paths pass through unchanged. A frozen-root MODULE identity without a translation (for
    example ``projects/cosmos3/cosmos3/configs/base/reasoner/config.py``) raises
    :class:`UnsupportedLegacyIdentityError` before anything is looked up or imported.
    """
    name = config_module_name(config_file)
    if name in _LEGACY_CONFIG_MODULES:
        return _LEGACY_CONFIG_MODULES[name]
    if is_frozen_identity(name):
        raise UnsupportedLegacyIdentityError(
            f"{config_file!r} is a frozen-root MODULE config without a framework translation; the inference route "
            "composes on the framework only. Add the supported module to LEGACY_CONFIG_FILES or use its framework twin."
        )
    return str(config_file)


def translate_target(dotted: str) -> str:
    """Map a supported legacy ``_type`` / ``_target_`` identity to its framework owner.

    Non-legacy identities pass through. A frozen-root identity without a translation raises
    :class:`UnsupportedLegacyIdentityError` rather than letting the composition resolve the frozen class.
    """
    if dotted in LEGACY_TARGETS:
        return LEGACY_TARGETS[dotted]
    for legacy_prefix, framework_prefix in _PREFIX_RULES:
        if dotted.startswith(legacy_prefix):
            twin = framework_prefix + dotted[len(legacy_prefix) :]
            if not _module_exists(twin):
                raise UnsupportedLegacyIdentityError(
                    f"{dotted!r} has no framework owner at {twin!r}; add the supported owner to LEGACY_TARGETS."
                )
            return twin
    if is_frozen_identity(dotted):
        raise UnsupportedLegacyIdentityError(
            f"{dotted!r} is a frozen-root identity without a framework translation; the inference route composes on "
            "the framework only. Add the supported owner to LEGACY_TARGETS or export the configuration with the legacy tool."
        )
    return dotted


_IDENTITY_KEYS = ("_type", "_target_")


def translate_document(value: Any) -> Any:
    """Return *value* with every ``_type`` / ``_target_`` string translated; all other keys and values are unchanged."""
    if isinstance(value, dict):
        return {
            key: translate_target(item) if key in _IDENTITY_KEYS and isinstance(item, str) else translate_document(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [translate_document(item) for item in value]
    return value
