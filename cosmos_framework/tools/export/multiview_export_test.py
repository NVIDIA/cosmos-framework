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

import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from cosmos_framework.configs.base.defaults.multiview_attention import (
    FRONT_RADAR,
    RADAR_VISIBLE_CAMERAS,
    RADARS,
    CrossViewAttentionMaskConfig,
    MultiviewAttentionConfig,
    MultiviewAttentionMaskConfig,
)
from cosmos_framework.testing.import_boundary import _Blocker, already_imported

from cosmos_framework.tools.export.multiview_export import (
    COSMOS3_MULTIVIEW_BACKBONE_TYPE,
    COSMOS3_MULTIVIEW_PIPELINE_CLASS,
    build_multiview_export_config,
    carry_exported_caption_metadata,
    validate_multiview_attention_metadata,
    validate_multiview_export_config,
    write_multiview_diffusers_metadata,
)
from cosmos_framework.tools.export.public_model_config import (
    build_public_model_config,
    load_model_config_from_hf_config,
)
from cosmos_framework.tools.export.radar_vae_export import registered_radar_tokenizer_config

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
_CAMERAS = ("camera_front_wide_120fov", "camera_rear_tele_30fov")


def _training_config(*, joint: bool = False) -> dict[str, Any]:
    model: dict[str, Any] = {
        "causal_training_strategy": "none",
        "video_temporal_causal": False,
        "joint_attn_implementation": "multiview",
        "multiview_attention": {
            "backend": "maskless",
            "mask": {
                "attention_scope": "decomposed",
                "cross_view": {"temporal_window_bounds": (-0.4, 0.0), "attends_first_frame": False},
                "lidar_attends_captions": True,
            },
        },
        "diffusion_expert_config": {"num_view_embeddings": 12, "lidar_patch_spatial_hw": 1},
    }
    if joint:
        model.update(_lidar_model_config())
    return {
        "model": {"config": model},
        "dataloader_train": {
            "dataloaders": {
                "inactive": {"ratio": 0},
                "multiview": {
                    "ratio": 1,
                    "dataloader": {
                        "dataset": {
                            "camera_keys": _CAMERAS,
                            "enable_per_camera_vae_encoding": True,
                            "share_vision_temporal_positions": True,
                            "separate_view_text_tokenization": True,
                        }
                    },
                },
            }
        },
    }


def _lidar_model_config() -> dict[str, Any]:
    return {
        "lidar_state_ch": 16,
        "lidar_fps": 10,
        "lidar_tokenizer": {
            "dtype": "float32",
            "sample_posterior": False,
            "streaming_chunk_frames": 20,
            "streaming_context_frames": 21,
            "network_config": {
                "resolution": (128, 1808),
                "patch_size": (2, 2),
                "depths": (1, 1, 1, 1),
                "temporal_downsample": (False, False, False),
                "z_dim": 16,
                "in_channels": 3,
                "out_channels": 3,
            },
            "range_projection": {
                "semantic_width": 1800,
                "model_width": 1808,
                "native_height": 128,
                "model_width_transform": "circular_pad",
                "intensity_encoding": "unit",
                "min_range_m": 0.0,
                "max_range_m": 100.0,
            },
        },
    }


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("backend", ["auto", "flex_triton", "flex_flash", "maskless"])
def test_canonical_contract_round_trip(tmp_path: Path, joint: bool, backend: str) -> None:
    source = _training_config(joint=joint)
    source["model"]["config"]["multiview_attention"]["backend"] = backend
    exported = build_multiview_export_config(source)
    expected_fields = {"cameras", "cross_view_past_window_seconds", "rig_view_embedding", "inference_defaults"}
    if joint:
        expected_fields |= {"lidar", "lidar_latent_patch_size_hw"}
        assert exported["lidar_latent_patch_size_hw"] == [1, 1]
        assert "version" not in exported["lidar"]
    assert set(exported) == expected_fields
    assert exported["cross_view_past_window_seconds"] == 0.4
    assert exported["rig_view_embedding"] == {
        "num_embeddings": 12,
        "camera_ids": {_CAMERAS[0]: 0, _CAMERAS[1]: 3},
        "lidar_id": 11,
    }
    hf_metadata = json.loads(json.dumps(exported))
    validate_multiview_attention_metadata(hf_metadata, source["model"])
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer/config.json").write_text('{"latent_patch_size": 2}')
    (tmp_path / "model_index.json").write_text("{}")
    write_multiview_diffusers_metadata(tmp_path, hf_metadata, per_view_captions=True)
    converted = json.loads((tmp_path / "transformer/config.json").read_text())
    assert converted["multiview"] == exported
    assert converted["backbone_type"] == COSMOS3_MULTIVIEW_BACKBONE_TYPE
    assert json.loads((tmp_path / "model_index.json").read_text())["_class_name"] == COSMOS3_MULTIVIEW_PIPELINE_CLASS


@pytest.mark.parametrize(
    "window",
    [None, 0.4, True, (-0.4, 0.4), (0.1, 0), (-1, -0.1), (float("nan"), 0), (-float("inf"), 0), (-1,), (False, 0)],
)
def test_incompatible_training_windows_are_rejected(window: Any) -> None:
    config = _training_config()
    config["model"]["config"]["multiview_attention"]["mask"]["cross_view"]["temporal_window_bounds"] = window
    with pytest.raises(ValueError, match="past-only bounds"):
        build_multiview_export_config(config)


@pytest.mark.parametrize("window", [(0, 0), [-0.4, 0], (-2, 0)])
def test_signed_windows_export_as_lookbacks(window: Any) -> None:
    config = _training_config()
    config["model"]["config"]["multiview_attention"]["mask"]["cross_view"]["temporal_window_bounds"] = window
    assert build_multiview_export_config(config)["cross_view_past_window_seconds"] == abs(window[0])


@pytest.mark.parametrize("window", [0.4, [-0.4, 0.0]])
@pytest.mark.parametrize("deduplicate", [None, False, True])
def test_legacy_attention_exports_without_mutating_source(window: Any, deduplicate: bool | None) -> None:
    source = _training_config()
    model = source["model"]["config"]
    attention = model["multiview_attention"]
    del attention["mask"]["cross_view"]
    attention["mask"].update(
        decomposed_temporal_window_seconds=window,
        decomposed_temporal_window_includes_first_frame=False,
        sensor_to_sensor_window=None,
    )
    if deduplicate is not None:
        attention["deduplicate_cross_view"] = deduplicate
    # The causal replay schema retains these names independently of the bidirectional mask.
    model["teacher_forcing_replay_policy"] = {
        "decomposed_temporal_window_seconds": 0.2,
        "deduplicate_cross_view": True,
    }
    original = deepcopy(source)
    exported = build_multiview_export_config(source)

    assert exported["cross_view_past_window_seconds"] == 0.4
    validate_multiview_attention_metadata(exported, source["model"])
    assert source == original


def test_attention_saved_with_the_cross_view_temporal_window_block_exports() -> None:
    """A training config saved before ``mask.cross_view`` exports the same past window."""
    source = _training_config()
    mask = source["model"]["config"]["multiview_attention"]["mask"]
    del mask["cross_view"]
    mask["cross_view_temporal_window"] = {"bounds": (-0.4, 0.0), "includes_first_frame": False}
    mask["sensor_attends_cross_view_action"] = False
    original = deepcopy(source)

    assert build_multiview_export_config(source)["cross_view_past_window_seconds"] == 0.4
    assert source == original


@pytest.mark.parametrize("container", ["omegaconf", "attrs"])
def test_structured_attention_exports(container: str) -> None:
    source = _training_config()
    model = source["model"]["config"]
    if container == "omegaconf":
        model["multiview_attention"] = OmegaConf.create(model["multiview_attention"])
    else:
        model["multiview_attention"] = MultiviewAttentionConfig(
            backend="maskless",
            mask=MultiviewAttentionMaskConfig(
                attention_scope="decomposed",
                cross_view=CrossViewAttentionMaskConfig(temporal_window_bounds=(-0.4, 0.0)),
            ),
        )
    assert build_multiview_export_config(source)["cross_view_past_window_seconds"] == 0.4


@pytest.mark.parametrize("legacy", [False, True])
def test_cross_view_first_frame_inclusion_is_rejected(legacy: bool) -> None:
    source = _training_config()
    mask = source["model"]["config"]["multiview_attention"]["mask"]
    if legacy:
        del mask["cross_view"]
        mask.update(decomposed_temporal_window_seconds=0.4, decomposed_temporal_window_includes_first_frame=True)
    else:
        mask["cross_view"]["attends_first_frame"] = True
    with pytest.raises(ValueError, match="attends_first_frame"):
        build_multiview_export_config(source)


def test_exported_attention_type_metadata_is_not_a_same_view_window() -> None:
    """HF export records a `_type` on each nested attention config, and Diffusers conversion reads it back."""
    source = _training_config()
    module = "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention"
    mask = source["model"]["config"]["multiview_attention"]["mask"]
    mask["_type"] = f"{module}.MultiviewAttentionMaskConfig"
    mask["cross_view"]["_type"] = f"{module}.CrossViewAttentionMaskConfig"
    mask["same_view_temporal_window"] = {
        "_type": f"{module}.SameViewTemporalWindowConfig",
        "sensor_to_sensor_bounds": None,
        "sensor_to_control_bounds": None,
        "control_to_control_bounds": None,
        "control_to_sensor_bounds": None,
    }
    exported = build_multiview_export_config(source)
    hf_config = {"model": build_public_model_config(source["model"])}

    validate_multiview_attention_metadata(exported, load_model_config_from_hf_config(hf_config))


@pytest.mark.parametrize("edge", ["sensor_to_sensor", "sensor_to_control", "control_to_control", "control_to_sensor"])
def test_same_view_temporal_windows_are_rejected(edge: str) -> None:
    source = _training_config()
    source["model"]["config"]["multiview_attention"]["mask"]["same_view_temporal_window"] = {
        f"{edge}_bounds": [-0.4, 0.0]
    }
    with pytest.raises(ValueError, match="same-view temporal windows"):
        build_multiview_export_config(source)


_SAME_VIEW_TYPE = "projects.cosmos3.cosmos3.configs.base.defaults.multiview_attention.SameViewTemporalWindowConfig"


def test_exported_same_view_type_marker_is_not_a_window() -> None:
    # Exported config.json omits default (None) bounds and keeps only the serializer's `_type` marker.
    source = _training_config()
    source["model"]["config"]["multiview_attention"]["mask"]["same_view_temporal_window"] = {"_type": _SAME_VIEW_TYPE}
    assert build_multiview_export_config(source)["cross_view_past_window_seconds"] == 0.4


def test_exported_same_view_window_with_type_marker_is_rejected() -> None:
    source = _training_config()
    source["model"]["config"]["multiview_attention"]["mask"]["same_view_temporal_window"] = {
        "_type": _SAME_VIEW_TYPE,
        "sensor_to_sensor_bounds": [-0.4, 0.0],
    }
    with pytest.raises(ValueError, match="sensor_to_sensor_bounds"):
        build_multiview_export_config(source)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("causal_training_strategy",), "teacher_forcing"),
        (("causal_training_strategy",), "teacher_forcing_dcm"),
        (("causal_training_strategy",), "diffusion_forcing"),
        (("video_temporal_causal",), True),
        (("joint_attn_implementation",), "sdpa"),
        (("multiview_attention", "backend"), "unknown"),
        (("multiview_attention", "mask", "attention_scope"), "same_view"),
        (("multiview_attention", "mask", "attention_scope"), "all_views"),
        (("multiview_attention", "mask", "lidar_attends_captions"), False),
        (("multiview_attention", "mask", "sensor_to_sensor_window"), [-1, 0]),
        (("diffusion_expert_config", "num_view_embeddings"), 0),
        (("diffusion_expert_config", "align_temporal_positions_across_views"), False),
        (("diffusion_expert_config", "lidar_patch_spatial_hw"), None),
    ],
)
def test_incompatible_source_architectures_are_rejected(path: tuple[str, ...], value: Any) -> None:
    source = _training_config(joint=True)
    node = source["model"]["config"]
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError):
        build_multiview_export_config(source)


@pytest.mark.parametrize("control_attends_sensor", [False, True])
def test_saved_control_attends_sensor_exports_whatever_its_value(control_attends_sensor: bool) -> None:
    """A training config saved with the removed switch exports, off as well as on: the edge is always on now."""
    source = _training_config(joint=True)
    source["model"]["config"]["multiview_attention"]["mask"]["control_attends_sensor"] = control_attends_sensor
    exported = build_multiview_export_config(source)
    assert exported == build_multiview_export_config(_training_config(joint=True))
    assert "control_attends_sensor" not in exported
    validate_multiview_attention_metadata(exported, source["model"])
    # Export validation upgrades a copy, leaving the training config as it was saved.
    assert source["model"]["config"]["multiview_attention"]["mask"]["control_attends_sensor"] is control_attends_sensor


@pytest.mark.parametrize(
    "field", ["share_vision_temporal_positions", "separate_view_text_tokenization", "enable_per_camera_vae_encoding"]
)
def test_incompatible_dataset_layout_is_rejected(field: str) -> None:
    source = _training_config()
    source["dataloader_train"]["dataloaders"]["multiview"]["dataloader"]["dataset"][field] = False
    with pytest.raises(ValueError):
        build_multiview_export_config(source)


@pytest.mark.parametrize("patch", [1, (1, 2), [2, 1]])
def test_independent_lidar_patches(patch: Any) -> None:
    source = _training_config(joint=True)
    source["model"]["config"]["diffusion_expert_config"]["lidar_patch_spatial_hw"] = patch
    exported = build_multiview_export_config(source)
    assert exported["lidar_latent_patch_size_hw"] == ([1, 1] if patch == 1 else list(patch))
    validate_multiview_attention_metadata(exported, source["model"])


@pytest.mark.parametrize(
    "field",
    [
        "schema_version",
        "backend",
        "max_views",
        "per_view_captions",
        "variable_view_count",
        "attention_scope",
        "decomposed_temporal_window_seconds",
        "lidar_patch_spatial_hw",
        "causal_training_strategy",
        "separate_view_text_tokenization",
        "control_attends_sensor",
        "lidar_attends_captions",
        "share_vision_temporal_positions",
        "align_temporal_positions_across_views",
    ],
)
def test_obsolete_contract_fields_are_rejected(field: str) -> None:
    source = _training_config(joint=True)
    exported = build_multiview_export_config(source)
    exported[field] = None
    with pytest.raises(ValueError, match="Unknown multiview fields"):
        validate_multiview_attention_metadata(exported, source["model"])


@pytest.mark.parametrize(
    "field",
    [
        "cameras",
        "rig_view_embedding",
        "cross_view_past_window_seconds",
        "inference_defaults",
        "lidar_latent_patch_size_hw",
    ],
)
def test_incomplete_contract_requires_reexport(field: str) -> None:
    exported = build_multiview_export_config(_training_config(joint=True))
    del exported[field]
    with pytest.raises(ValueError):
        validate_multiview_export_config(exported)


@pytest.mark.parametrize("field", ["sigma_max", "negative_metadata_mode"])
def test_ignored_defaults_are_rejected(field: str) -> None:
    exported = build_multiview_export_config(_training_config())
    exported["inference_defaults"][field] = None
    with pytest.raises(ValueError, match="inference_defaults"):
        validate_multiview_export_config(exported)


@pytest.mark.parametrize(
    "field", ["cross_view_past_window_seconds", "rig_view_embedding", "lidar_latent_patch_size_hw", "lidar"]
)
def test_stale_sensor_or_attention_metadata_requires_reexport(field: str) -> None:
    source = _training_config(joint=True)
    exported = build_multiview_export_config(source)
    if field == "cross_view_past_window_seconds":
        exported[field] = 0.2
    elif field == "rig_view_embedding":
        exported[field]["camera_ids"] = {_CAMERAS[0]: 3, _CAMERAS[1]: 0}
    elif field == "lidar_latent_patch_size_hw":
        exported[field] = [2, 2]
    else:
        exported[field]["fps"] = 20.0
    with pytest.raises(ValueError, match="Stale multiview metadata"):
        validate_multiview_attention_metadata(exported, source["model"])


def test_largest_trained_rig_defines_export_order() -> None:
    source = _training_config()
    entry = source["dataloader_train"]["dataloaders"]["multiview"]
    source["dataloader_train"]["dataloaders"]["subset"] = deepcopy(entry)
    source["dataloader_train"]["dataloaders"]["subset"]["dataloader"]["dataset"]["camera_keys"] = _CAMERAS[:1]
    assert build_multiview_export_config(source)["cameras"] == list(_CAMERAS)
    entry["dataloader"]["dataset"]["camera_keys"] = ("camera_cross_right_120fov",)
    with pytest.raises(ValueError, match="ordered subsets"):
        build_multiview_export_config(source)


def test_unknown_physical_camera_is_rejected() -> None:
    source = _training_config()
    source["dataloader_train"]["dataloaders"]["multiview"]["dataloader"]["dataset"]["camera_keys"] = ("unknown",)
    with pytest.raises(ValueError, match="known MADS camera keys"):
        build_multiview_export_config(source)


def test_rig_view_embedding_reads_the_framework_camera_table(
    frozen_roots_forbidden: _Blocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The MADS camera ids come from the framework's own table: the export needs no frozen dataset module."""
    for name in already_imported():
        monkeypatch.delitem(sys.modules, name)
    exported = build_multiview_export_config(_training_config())
    assert exported["rig_view_embedding"]["camera_ids"] == {_CAMERAS[0]: 0, _CAMERAS[1]: 3}
    assert frozen_roots_forbidden.attempted == []


def test_carry_exported_caption_metadata_keeps_the_layout_the_export_recorded() -> None:
    """A per-camera-caption checkpoint has to say so, or serving reads it as one merged prompt."""
    converted: dict[str, Any] = {"model_type": "cosmos3_omni", "architectures": ["X"]}

    carry_exported_caption_metadata(
        converted,
        {
            "per_view_captions": True,
            "per_view_caption_task": "av_joint_camera_lidar_transfer",
            "backbone_type": COSMOS3_MULTIVIEW_BACKBONE_TYPE,
        },
    )

    assert converted["per_view_captions"] is True
    assert converted["per_view_caption_task"] == "av_joint_camera_lidar_transfer"
    # only the caption keys ride along; the export's other top-level keys are the converter's call
    assert "backbone_type" not in converted
    assert converted["model_type"] == "cosmos3_omni"
    assert converted["architectures"] == ["X"]


def test_carry_exported_caption_metadata_distinguishes_recorded_false_from_absent() -> None:
    """``False`` is a claim the export made; an absent key is not, and must not become one."""
    from_merged_export: dict[str, Any] = {}
    carry_exported_caption_metadata(from_merged_export, {"per_view_captions": False})
    assert from_merged_export == {"per_view_captions": False}

    from_old_export: dict[str, Any] = {}
    carry_exported_caption_metadata(from_old_export, {"backbone_type": COSMOS3_MULTIVIEW_BACKBONE_TYPE})
    assert from_old_export == {}


def test_carry_exported_caption_metadata_carries_the_layout_without_the_task() -> None:
    """The exporter omits the task when its streams disagree; that must not drop the layout too."""
    converted: dict[str, Any] = {}

    carry_exported_caption_metadata(converted, {"per_view_captions": True})

    assert converted == {"per_view_captions": True}












