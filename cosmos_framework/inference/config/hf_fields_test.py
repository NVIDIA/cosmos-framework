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

"""Field-level contract of the HF metadata adapter against the shared MoT value schemas.

The adapter is the only inference module that constructs ``MoTPipelineConfig``
and ``DiffusionExpertConfig`` by keyword. A field removed or renamed upstream
must fail here, on CPU, rather than at checkpoint load time. The published
metadata fixtures are literal copies of the keys the adapter reads from
``nvidia/Cosmos3-Nano`` (``config.json``, ``transformer/config.json``,
``vae/config.json`` and ``scheduler/scheduler_config.json``).
"""

from __future__ import annotations

import ast
import inspect
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import attrs
import pytest
import torch

from cosmos_framework.configs.base.defaults.high_resolution import (
    HighResolutionConfig,
    ResolutionCapability,
)
from cosmos_framework.configs.base.defaults.multiview_attention import (
    MultiviewAttentionConfig,
    MultiviewAttentionMaskConfig,
)
from cosmos_framework.inference.config import hf
from cosmos_framework.inference.config.hf import pipeline_config_from_hf
from cosmos_framework.model.attention.flex import torch_backend as flex_attention_module
from cosmos_framework.trainer.pipelines.mot.config import (
    DiffusionExpertConfig,
    FixedStepSamplerConfig,
    MoTPipelineConfig,
    RectifiedFlowInferenceConfig,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

SCHEMAS: dict[str, type] = {
    # Author-written config keywords remain statically enumerable. Historical multiview values
    # instead go through attrs constructors; typed-result and invalid-input cases below
    # cover that decoding boundary without admitting splats to this source keyword audit.
    "MoTPipelineConfig": MoTPipelineConfig,
    "DiffusionExpertConfig": DiffusionExpertConfig,
    "RectifiedFlowInferenceConfig": RectifiedFlowInferenceConfig,
    "FixedStepSamplerConfig": FixedStepSamplerConfig,
}


def _nano_model_config() -> dict[str, Any]:
    return {
        "model_type": "cosmos3_omni",
        "text_config": {
            "model_type": "qwen3_vl_text",
            "hidden_size": 4096,
            "num_hidden_layers": 36,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 151936,
        },
        "vision_config": {"model_type": "qwen3_vl"},
        "tie_word_embeddings": False,
        "image_token_id": 151655,
        "video_token_id": 151656,
        "vision_start_token_id": 151652,
        "vision_end_token_id": 151653,
        "model": {"config": {"_type": "omni_mot_model_config", "fixed_step_sampler_config": None}},
    }


def _nano_transformer_config() -> dict[str, Any]:
    return {
        "_class_name": "Cosmos3OmniTransformer",
        "action_dim": 64,
        "action_gen": True,
        "base_fps": 24,
        "dtype": "bfloat16",
        "enable_fps_modulation": True,
        "joint_attn_implementation": "two_way",
        "latent_channel": 48,
        "latent_patch_size": 2,
        "max_action_dim": 64,
        "model_type": "qwen3_vl_text",
        "num_embodiment_domains": 32,
        "qk_norm_for_diffusion": True,
        "qk_norm_for_text": True,
        "sound_dim": 64,
        "sound_gen": True,
        "sound_latent_fps": 25,
        "temporal_compression_factor_sound": 1,
        "timestep_scale": 0.001,
        "unified_3d_mrope_reset_spatial_ids": True,
        "unified_3d_mrope_temporal_modality_margin": 15000,
        "use_moe": True,
        "video_temporal_causal": False,
    }


def _nano_vae_config() -> dict[str, Any]:
    return {"_class_name": "AutoencoderKLWan", "z_dim": 48, "scale_factor_spatial": 16, "scale_factor_temporal": 4}


def _nano_scheduler_config() -> dict[str, Any]:
    return {
        "_class_name": "UniPCMultistepScheduler",
        "prediction_type": "flow_prediction",
        "num_train_timesteps": 1000,
        "flow_shift": 1.0,
        "use_dynamic_shifting": False,
        "solver_order": 2,
    }


def _nano(**overrides: Any) -> MoTPipelineConfig:
    return pipeline_config_from_hf(
        _nano_model_config(), _nano_transformer_config(), _nano_vae_config(), _nano_scheduler_config(), **overrides
    )


def _field_names(schema: type) -> set[str]:
    return {field.name for field in attrs.fields(schema)}


def _undeclared_constructor_keywords(source: str) -> list[str]:
    """Keywords passed to a shared schema constructor that the attrs class does not declare.

    Positional arguments and ``**`` splats are reported too, because they would
    hide a keyword from this check.
    """
    tree = ast.parse(source)
    offenders = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SCHEMAS):
            continue
        declared = _field_names(SCHEMAS[node.func.id])
        if node.args:
            offenders.append(f"{node.lineno} {node.func.id}: positional arguments")
        for keyword in node.keywords:
            if keyword.arg is None:
                offenders.append(f"{node.lineno} {node.func.id}: ** splat")
            elif keyword.arg not in declared:
                offenders.append(f"{node.lineno} {node.func.id}: undeclared field {keyword.arg}")
    return offenders


def _constructor_calls(source: str) -> dict[str, int]:
    tree = ast.parse(source)
    counts = dict.fromkeys(SCHEMAS, 0)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SCHEMAS:
            counts[node.func.id] += 1
    return counts


def _attribute_path(target: ast.expr) -> list[str] | None:
    """``config.a.b.c`` -> ["config", "a", "b", "c"]; None for any other target shape."""
    parts: list[str] = []
    node = target
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or not parts:
        return None
    parts.append(node.id)
    return parts[::-1]


def _undeclared_assignment_paths(source: str, root_name: str = "config") -> tuple[list[str], int]:
    """Attribute assignments rooted at ``config`` whose path is not a declared nested attrs field."""
    tree = ast.parse(source)
    offenders = []
    checked = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            path = _attribute_path(target)
            if path is None or path[0] != root_name:
                continue
            checked += 1
            owner: Any = MoTPipelineConfig()
            for index, name in enumerate(path[1:], start=1):
                if not attrs.has(type(owner)) or name not in _field_names(type(owner)):
                    offenders.append(f"{node.lineno} {'.'.join(path)}: {'.'.join(path[: index + 1])} is not a field")
                    break
                if index < len(path) - 1:
                    owner = getattr(owner, name)
    return offenders, checked


def _adapter_source() -> str:
    return inspect.getsource(hf)


def test_every_constructor_keyword_is_a_declared_schema_field() -> None:
    source = _adapter_source()
    calls = _constructor_calls(source)
    assert calls == {
        "MoTPipelineConfig": 1,
        "DiffusionExpertConfig": 1,
        "RectifiedFlowInferenceConfig": 1,
        "FixedStepSamplerConfig": 1,
    }, calls
    assert _undeclared_constructor_keywords(source) == []


def test_every_nested_assignment_targets_a_declared_schema_field() -> None:
    offenders, checked = _undeclared_assignment_paths(_adapter_source())
    assert checked >= 8, checked
    assert offenders == []


@pytest.mark.parametrize(
    "source,expected",
    [
        (
            "DiffusionExpertConfig(base_fps=24, no_such_field=1)\n",
            ["1 DiffusionExpertConfig: undeclared field no_such_field"],
        ),
        (
            "MoTPipelineConfig(state_ch=48, align_temporal_positions_across_views=False)\n",
            ["1 MoTPipelineConfig: undeclared field align_temporal_positions_across_views"],
        ),
        ("RectifiedFlowInferenceConfig(1000, shift=1.0)\n", ["1 RectifiedFlowInferenceConfig: positional arguments"]),
        ("MoTPipelineConfig(**published)\n", ["1 MoTPipelineConfig: ** splat"]),
        ("DiffusionExpertConfig(base_fps=24, patch_spatial=2)\n", []),
        (
            "DiffusionExpertConfig(radar_latent_channel_size=128)\n",
            ["1 DiffusionExpertConfig: undeclared field radar_latent_channel_size"],
        ),
        (
            "MoTPipelineConfig(num_view_embeddings=12)\n",
            ["1 MoTPipelineConfig: undeclared field num_view_embeddings"],
        ),
    ],
    ids=[
        "unknown_keyword",
        "field_on_wrong_schema",
        "positional",
        "splat",
        "declared",
        "radar_width",
        "view_vocabulary",
    ],
)
def test_constructor_keyword_checker_flags_each_hidden_or_unknown_form(source: str, expected: list[str]) -> None:
    assert _undeclared_constructor_keywords(source) == expected


@pytest.mark.parametrize(
    "source,expected",
    [
        ("config.multiview_attention.mask.attention_scope = 'all_views'\n", []),
        ("config.vlm_config.use_system_prompt = True\n", []),
        (
            "config.vlm_config.removed_flag = True\n",
            ["1 config.vlm_config.removed_flag: config.vlm_config.removed_flag is not a field"],
        ),
        (
            "config.flex_attention.enabled = True\n",
            ["1 config.flex_attention.enabled: config.flex_attention is not a field"],
        ),
        ("config.precision.bits = 16\n", ["1 config.precision.bits: config.precision.bits is not a field"]),
    ],
    ids=["nested_declared", "declared", "removed_leaf", "removed_branch", "through_a_scalar"],
)
def test_assignment_path_checker_flags_removed_nested_fields(source: str, expected: list[str]) -> None:
    offenders, checked = _undeclared_assignment_paths(source)
    assert checked == 1
    assert offenders == expected


@pytest.mark.parametrize(
    "precision,expected",
    [(None, "bfloat16"), ("float32", "float32"), ("float16", "float16"), ("bfloat16", "bfloat16")],
)
def test_precision_override_is_reflected_in_the_shared_config(precision: str | None, expected: str) -> None:
    config = _nano(precision=precision)
    assert config.precision == expected
    assert isinstance(getattr(torch, config.precision), torch.dtype)
    assert config.parallelism.enable_inference_mode is True
    assert config.ema.enabled is False
    assert config.activation_checkpointing.mode == "none"


def test_hf_conversion_keeps_the_shared_activation_checkpointing_default_unchanged() -> None:
    shared = MoTPipelineConfig().activation_checkpointing
    assert shared.mode == "full"
    config = _nano()
    assert config.activation_checkpointing.mode == "none"
    assert config.activation_checkpointing is not shared
    assert MoTPipelineConfig().activation_checkpointing is shared and shared.mode == "full"


def test_precision_falls_back_to_bfloat16_without_published_dtype_and_rejects_unknown_values() -> None:
    transformer = _nano_transformer_config()
    del transformer["dtype"]
    assert pipeline_config_from_hf(_nano_model_config(), transformer).precision == "bfloat16"
    with pytest.raises(ValueError, match="Unsupported inference compute precision"):
        _nano(precision="int8")


def test_scheduler_metadata_lands_in_the_rectified_flow_inference_config() -> None:
    nano = _nano().rectified_flow_inference_config
    assert type(nano) is RectifiedFlowInferenceConfig
    assert (nano.scheduler_type, nano.num_train_timesteps, nano.shift, nano.use_dynamic_shifting) == (
        "unipc",
        1000,
        1.0,
        False,
    )
    assert _nano().diffusion_expert_config.timestep_range == pytest.approx(0.001 * 1000)

    scheduler = _nano_scheduler_config() | {"num_train_timesteps": 500, "flow_shift": 3, "use_dynamic_shifting": True}
    config = pipeline_config_from_hf(_nano_model_config(), _nano_transformer_config(), _nano_vae_config(), scheduler)
    sampler = config.rectified_flow_inference_config
    assert (sampler.num_train_timesteps, sampler.shift, sampler.use_dynamic_shifting) == (500, 3.0, True)
    assert isinstance(sampler.shift, float)
    assert config.diffusion_expert_config.timestep_range == pytest.approx(0.001 * 500)

    absent = pipeline_config_from_hf(_nano_model_config(), _nano_transformer_config(), _nano_vae_config(), None)
    assert attrs.asdict(absent.rectified_flow_inference_config) == attrs.asdict(RectifiedFlowInferenceConfig())


@pytest.mark.parametrize(
    "override,match",
    [
        ({"_class_name": "FlowMatchEulerDiscreteScheduler"}, "flow-prediction UniPC scheduler"),
        ({"_class_name": "DPMSolverMultistepScheduler"}, "flow-prediction UniPC scheduler"),
        ({"prediction_type": "epsilon"}, "flow-prediction UniPC scheduler"),
        ({"prediction_type": "v_prediction"}, "flow-prediction UniPC scheduler"),
        ({"num_train_timesteps": 0}, "must be positive"),
        ({"flow_shift": -1.0}, "must be positive"),
    ],
    ids=["euler", "dpm", "epsilon", "v_prediction", "zero_timesteps", "negative_shift"],
)
def test_unsupported_scheduler_metadata_is_rejected(override: dict[str, Any], match: str) -> None:
    scheduler = _nano_scheduler_config() | override
    with pytest.raises(ValueError, match=match):
        pipeline_config_from_hf(_nano_model_config(), _nano_transformer_config(), _nano_vae_config(), scheduler)


def test_generation_flags_and_latent_geometry_come_from_the_published_architecture() -> None:
    inputs = (_nano_model_config(), _nano_transformer_config(), _nano_vae_config(), _nano_scheduler_config())
    before = deepcopy(inputs)
    nano = pipeline_config_from_hf(*inputs)
    assert inputs == before
    assert (nano.action_gen, nano.sound_gen, nano.vision_gen) == (True, True, True)
    assert (nano.state_ch, nano.latent_downsample_factor, nano.temporal_compression_factor_vision) == (48, 16, 4)
    assert (nano.max_action_dim, nano.num_embodiment_domains, nano.temporal_compression_factor_sound) == (64, 32, 1)
    assert (nano.sound_dim, nano.sound_latent_fps, nano.joint_attn_implementation) == (64, 25, "two_way")
    assert (nano.diffusion_expert_config.base_fps, nano.diffusion_expert_config.patch_spatial) == (24, 2)
    assert nano.diffusion_expert_config.unified_3d_mrope_temporal_modality_margin == 15000
    assert nano.video_temporal_causal is False
    assert nano.vlm_config.model_instance["family"] == "qwen3_vl"
    assert nano.vlm_config.model_instance["include_visual"] is False
    assert _nano(include_visual=True).vlm_config.model_instance["include_visual"] is True

    # The same adapter over different published values yields different settings.
    transformer = _nano_transformer_config() | {
        "action_gen": False,
        "sound_gen": False,
        "latent_channel": 16,
        "action_dim": 32,
        "max_action_dim": 32,
        "base_fps": 30,
        "sound_dim": 128,
        "temporal_compression_factor_sound": 4,
    }
    vae = {"z_dim": 16, "scale_factor_spatial": 8, "scale_factor_temporal": 1}
    other = pipeline_config_from_hf(_nano_model_config(), transformer, vae, _nano_scheduler_config())
    assert (other.action_gen, other.sound_gen) == (False, False)
    assert (other.state_ch, other.latent_downsample_factor, other.temporal_compression_factor_vision) == (16, 8, 1)
    assert (other.max_action_dim, other.sound_dim, other.temporal_compression_factor_sound) == (32, 128, 4)
    assert other.diffusion_expert_config.base_fps == 30

    # Shared training defaults are neither the source of these values nor changed by resolving them.
    defaults = MoTPipelineConfig()
    assert (defaults.state_ch, defaults.latent_downsample_factor, defaults.action_gen) != (48, 16, True)
    assert attrs.asdict(MoTPipelineConfig()) == attrs.asdict(defaults)


@pytest.mark.parametrize("missing", ["latent_channel", "latent_patch_size", "base_fps", "max_action_dim"])
def test_required_architecture_values_do_not_fall_back_to_training_defaults(missing: str) -> None:
    transformer = _nano_transformer_config()
    del transformer[missing]
    if missing == "max_action_dim":
        del transformer["action_dim"]
    with pytest.raises(KeyError, match=missing):
        pipeline_config_from_hf(_nano_model_config(), transformer, _nano_vae_config(), _nano_scheduler_config())


def test_vae_latent_channels_must_match_the_transformer() -> None:
    vae = _nano_vae_config() | {"z_dim": 16}
    with pytest.raises(ValueError, match="latent channels do not match"):
        pipeline_config_from_hf(_nano_model_config(), _nano_transformer_config(), vae, _nano_scheduler_config())


@pytest.mark.parametrize("backend,expected", [("triton", "flex_triton"), ("flash", "flex_flash")])
# The published metadata may still set the removed switch, either way; the edge is always on now.
@pytest.mark.parametrize("control_attends_sensor", [True, False])
def test_pre_t_multiview_metadata_uses_the_current_pathway_and_mask(
    backend: str, expected: str, control_attends_sensor: bool
) -> None:
    transformer = _nano_transformer_config() | {
        "use_multiview_flex_attention": True,
        "flex_attention_backend": backend,
        "attention_scope": "decomposed",
        "control_attends_sensor": control_attends_sensor,
        "decomposed_temporal_window_seconds": 0.75,
    }
    before = deepcopy(transformer)
    config = pipeline_config_from_hf(_nano_model_config(), transformer)
    assert type(config.multiview_attention) is MultiviewAttentionConfig
    assert type(config.multiview_attention.mask) is MultiviewAttentionMaskConfig
    assert config.joint_attn_implementation == "multiview"
    assert config.multiview_attention.backend == expected
    assert config.multiview_attention.mask.attention_scope == "decomposed"
    assert not hasattr(config.multiview_attention.mask, "control_attends_sensor")
    assert config.multiview_attention.mask.cross_view.temporal_window_bounds == (-0.75, 0.0)
    assert not config.multiview_attention.mask.cross_view.attends_first_frame
    assert not hasattr(config, "flex_attention")
    assert transformer == before


@pytest.mark.parametrize("flash_available,expected", [(False, "flex_triton"), (True, "flex_flash")])
def test_historical_auto_preserves_the_flex_only_policy(
    monkeypatch: pytest.MonkeyPatch, flash_available: bool, expected: str
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    devices: list[torch.device] = []

    def flash_reason(device: torch.device) -> str | None:
        devices.append(device)
        return None if flash_available else "FA4 unavailable"

    monkeypatch.setattr(flex_attention_module, "flash_backend_unavailable_reason", flash_reason)
    transformer = _nano_transformer_config() | {
        "use_multiview_flex_attention": True,
        "flex_attention_backend": "auto",
        "attention_scope": "same_view",
    }
    before = deepcopy(transformer)
    config = pipeline_config_from_hf(_nano_model_config(), transformer)
    attention = config.multiview_attention
    assert devices == [torch.device("cuda", 0)]
    assert attention.backend == expected
    assert transformer == before


@pytest.mark.parametrize("backend", ["maskless", "flex_flash", "unknown"])
def test_historical_flex_metadata_rejects_unknown_backend_values(backend: str) -> None:
    transformer = _nano_transformer_config() | {"use_multiview_flex_attention": True, "flex_attention_backend": backend}
    with pytest.raises(ValueError, match="Unsupported historical FlexAttention backend"):
        pipeline_config_from_hf(_nano_model_config(), transformer)


def test_pre_t_multiview_flag_rejects_an_incompatible_joint_pathway() -> None:
    transformer = _nano_transformer_config() | {
        "joint_attn_implementation": "three_way",
        "use_multiview_flex_attention": True,
    }
    with pytest.raises(ValueError, match="multiview attention pathway"):
        pipeline_config_from_hf(_nano_model_config(), transformer)


@pytest.mark.parametrize(
    "saved",
    [
        {"backend": "maskless", "mask": {"attention_scope": "decomposed"}},
        {"_type": "flex_attention_config", "mask": {"_type": "flex_attention_mask_config"}},
    ],
)
def test_unpublished_transformer_multiview_spelling_is_rejected(saved: dict[str, Any]) -> None:
    transformer = _nano_transformer_config() | {"multiview_attention_config": saved}
    before = deepcopy(transformer)
    with pytest.raises(ValueError, match="Unsupported transformer.multiview_attention_config spelling"):
        pipeline_config_from_hf(_nano_model_config(), transformer)
    assert transformer == before


def test_hf_preserves_non_default_rig_and_sensor_construction_metadata() -> None:
    transformer = _nano_transformer_config() | {
        "num_view_embeddings": 12,
        "lidar_patch_spatial_hw": [1, 4],
        "radar_patch_spatial_hw": [2, 4],
        "lidar_latent_channel_size": 128,
        "radar_latent_channel_size": 96,
    }
    before = deepcopy(transformer)
    config = pipeline_config_from_hf(_nano_model_config(), transformer)
    expert = config.diffusion_expert_config
    assert expert.num_view_embeddings == 12
    assert expert.lidar_patch_spatial_hw == [1, 4]
    assert expert.radar_patch_spatial_hw == [2, 4]
    assert config.lidar_state_ch == 128
    assert config.radar_state_ch == 96
    expert.lidar_patch_spatial_hw[0] = 8
    expert.radar_patch_spatial_hw[0] = 8
    assert transformer == before
    defaults = _nano().diffusion_expert_config
    assert defaults.num_view_embeddings == 0
    assert defaults.lidar_patch_spatial_hw is None
    assert defaults.radar_patch_spatial_hw is None
    assert _nano().radar_state_ch is None
    assert _nano().radar_sensor_embedding_slots == 0


def test_hf_reads_the_surround_radar_sensor_embedding_slots() -> None:
    """A 5-radar checkpoint publishes its per-sensor embedding row count; inference must build the same table."""
    radar = {"radar_patch_spatial_hw": [2, 4], "radar_latent_channel_size": 96}
    # The saved root model.config carries the training field (front + 4 corners).
    model_config = _nano_model_config() | {"model": {"config": {"radar_sensor_embedding_slots": 5}}}
    assert pipeline_config_from_hf(model_config, _nano_transformer_config() | radar).radar_sensor_embedding_slots == 5
    # The transformer metadata keeps precedence over the root block, as for every other architecture key.
    transformer = _nano_transformer_config() | radar | {"radar_sensor_embedding_slots": 3}
    assert pipeline_config_from_hf(model_config, transformer).radar_sensor_embedding_slots == 3
    # An integral float from JSON metadata is the declared int.
    transformer = _nano_transformer_config() | radar | {"radar_sensor_embedding_slots": 5.0}
    slots = pipeline_config_from_hf(_nano_model_config(), transformer).radar_sensor_embedding_slots
    assert slots == 5 and type(slots) is int
    # Front radar only / no radar: absent or null is no table.
    for value in ({}, {"radar_sensor_embedding_slots": None}):
        transformer = _nano_transformer_config() | radar | value
        assert pipeline_config_from_hf(_nano_model_config(), transformer).radar_sensor_embedding_slots == 0


@pytest.mark.parametrize("bad", [-1, 2.5, True, "5"])
def test_hf_rejects_a_malformed_radar_sensor_embedding_slot_count(bad: Any) -> None:
    transformer = _nano_transformer_config() | {"radar_sensor_embedding_slots": bad}
    with pytest.raises(ValueError, match="radar_sensor_embedding_slots"):
        pipeline_config_from_hf(_nano_model_config(), transformer)


def test_a_radar_snapshot_declares_its_heads_and_scan_rate_in_the_root_block() -> None:
    """tools/export/hf_snapshot.py --radar-tokenizer-checkpoint writes radar_state_ch / radar_fps into the root model.config
    (as the Transfer-Auto publication does for LiDAR); a base publication's null radar_state_ch declares no heads."""
    model_config = _nano_model_config()
    model_config["model"]["config"].update(radar_state_ch=128, radar_fps=20.0, radar_independent_inference_noise=True)
    config = pipeline_config_from_hf(model_config, _nano_transformer_config())
    assert (config.radar_state_ch, config.radar_fps, config.radar_independent_inference_noise) == (128, 20.0, True)
    model_config["model"]["config"].update(radar_state_ch=None, radar_fps=None)
    model_config["model"]["config"].pop("radar_independent_inference_noise")
    config = pipeline_config_from_hf(model_config, _nano_transformer_config())
    assert (config.radar_state_ch, config.radar_fps, config.radar_independent_inference_noise) == (None, None, False)


# ---------------------------------------------------------------------------
# F12 (2026-10-30): the root diffusion_expert_config wins; integral floats of the transformer metadata coerce on the fallback only
# ---------------------------------------------------------------------------

_SIM_AUTO_DOCS = (
    Path(__file__).parents[2]
    / "runtime"
    / "manifests"
    / "interactive"
    / "testdata"
    / "cosmos3_nano_sim_auto_612c1ce317e"
)


def _sim_auto() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    load = lambda name: json.loads((_SIM_AUTO_DOCS / name).read_text())  # noqa: E731
    return load("config.json"), load("transformer_config.json"), load("vae_config.json"), load("scheduler_config.json")


# reads the interactive manifest testdata, not released


# reads the interactive manifest testdata, not released


# legacy: packages/cosmos3/cosmos3/common/public_model_config.py structures the published root model.config wholesale,
# so its high_resolution block (a51298a600c) and packed-token ceiling reach the model the LR-to-HR request runs on.
_SR_CAPABILITY = {
    "modality": "image2image",
    "hr_resolution": "1080",
    "num_frames": 1,
    "tokenizer_resolution": "1080",
    "lr_resolution": "544",
}


def _nano_sr_model_config(**high_resolution: Any) -> dict[str, Any]:
    model_config = _nano_model_config()
    model_config["model"]["config"]["high_resolution"] = {
        "enabled": True,
        "inference_capabilities_enabled": True,
        "sr_workflow": "sequence_lr_conditioning",
        "capabilities": [dict(_SR_CAPABILITY)],
        **high_resolution,
    }
    model_config["model"]["config"]["max_num_tokens_after_packing"] = 74_000
    return model_config


def test_published_high_resolution_capabilities_reach_the_pipeline_config() -> None:
    from cosmos_framework.data.generator.conditioning.superresolution_helpers import (
        sequence_lr_conditioning_enabled,
    )

    config = pipeline_config_from_hf(
        _nano_sr_model_config(), _nano_transformer_config(), _nano_vae_config(), _nano_scheduler_config()
    )

    assert config.high_resolution == HighResolutionConfig(
        enabled=True,
        inference_capabilities_enabled=True,
        sr_workflow="sequence_lr_conditioning",
        capabilities=[ResolutionCapability(**_SR_CAPABILITY)],
    )
    assert sequence_lr_conditioning_enabled(config)
    assert config.max_num_tokens_after_packing == 74_000


def test_published_config_without_high_resolution_keeps_the_disabled_default() -> None:
    from cosmos_framework.data.generator.conditioning.superresolution_helpers import (
        sequence_lr_conditioning_enabled,
    )

    config = _nano()

    assert config.high_resolution == HighResolutionConfig()
    assert not sequence_lr_conditioning_enabled(config)
    assert config.max_num_tokens_after_packing == attrs.fields(MoTPipelineConfig).max_num_tokens_after_packing.default


@pytest.mark.parametrize(
    ("high_resolution", "error", "message"),
    [
        ({"sr_workflow": "none"}, ValueError, "requires an SR workflow"),
        ({"unknown_field": True}, TypeError, "unknown_field"),
        ({"capabilities": [{**_SR_CAPABILITY, "unknown_field": 1}]}, TypeError, "unknown_field"),
        ({"capabilities": "1080"}, TypeError, "must be a list"),
    ],
)
def test_published_high_resolution_block_is_validated_by_the_schema(
    high_resolution: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        pipeline_config_from_hf(
            _nano_sr_model_config(**high_resolution),
            _nano_transformer_config(),
            _nano_vae_config(),
            _nano_scheduler_config(),
        )


# A published action checkpoint's noise schedule (``model.config.rectified_flow_training_config``) reaches the config.
def _nano_with_schedule(block: Any) -> MoTPipelineConfig:
    model_config = _nano_model_config()
    model_config["model"]["config"]["rectified_flow_training_config"] = block
    return pipeline_config_from_hf(
        model_config, _nano_transformer_config(), _nano_vae_config(), _nano_scheduler_config()
    )


def test_published_action_schedule_reaches_the_pipeline_config() -> None:
    config = _nano_with_schedule({"independent_action_schedule": True, "shift_action": 1})
    assert config.rectified_flow_training_config.independent_action_schedule is True
    assert config.rectified_flow_training_config.shift_action == 1
    # An integral float is the int the schema declares.
    flo = _nano_with_schedule({"independent_action_schedule": True, "shift_action": 1.0})
    assert flo.rectified_flow_training_config.shift_action == 1
    assert type(flo.rectified_flow_training_config.shift_action) is int


def test_published_config_without_an_action_schedule_keeps_the_shared_schedule_default() -> None:
    default = _nano().rectified_flow_training_config
    for block in (None, {}):
        restored = _nano_with_schedule(block).rectified_flow_training_config
        assert restored.independent_action_schedule == default.independent_action_schedule
        assert restored.shift_action == default.shift_action
    assert _nano_with_schedule({"shift_action": None}).rectified_flow_training_config.shift_action is None


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ("independent", "must be a mapping"),
        ({"independent_action_schedule": 1}, "independent_action_schedule must be a boolean"),
        ({"shift_action": True}, "shift_action must be an integer"),
        ({"shift_action": 1.5}, "shift_action must be an integer"),
        ({"shift_action": "1"}, "shift_action must be an integer"),
    ],
)
def test_published_action_schedule_is_validated(block: Any, message: str) -> None:
    with pytest.raises(TypeError, match=message):
        _nano_with_schedule(block)
