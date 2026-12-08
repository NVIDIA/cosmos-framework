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

import copy
import json
import struct
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.tools.export.cosmos3_nano_sim_auto_export import (
    SIM_AUTO_ARTIFACT_FILENAME,
    SIM_AUTO_ARTIFACT_KEY,
    SIM_AUTO_MANIFEST_FILENAME,
    SIM_AUTO_PIPELINE_CLASS,
    apply_sim_auto_manifest,
    build_sim_auto_manifest,
    find_sim_auto_manifest,
    load_sim_auto_manifest,
    validate_sim_auto_manifest,
    write_sim_auto_manifest,
)
from cosmos_framework.tools.export.cosmos3_nano_sim_bimanual_export import sha256_checkpoint

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _lidar_tokenizer() -> dict:
    return {
        "dtype": "float32",
        "sample_posterior": False,
        "apply_validity_mask": True,
        "streaming_chunk_frames": 20,
        "streaming_context_frames": 21,
        "network_config": {
            "base_channels": 128,
            "bottleneck_3d": True,
            "bottleneck_3d_causal_time": True,
            "bottleneck_3d_max_t": 32,
            "bottleneck_3d_rope": True,
            "depths": [3, 3, 3, 3],
            "dilation": [1, 1, 1, 1],
            "formulation": "VAE",
            "in_channels": 3,
            "mapping_depth": 2,
            "mask_as_input": False,
            "mlp_ratio": 3.0,
            "num_heads": [4, 4, 8, 8],
            "out_channels": 3,
            "patch_size": [2, 2],
            "positional_embedding": "learnable_embedding",
            "resolution": [128, 1808],
            "temporal_downsample": [False, False, False],
            "temporal_upsample": [False, False, False],
            "window_size": [5, 45],
            "z_dim": 128,
        },
        "range_projection": {
            "azimuth_end_degrees": -180.0,
            "azimuth_endpoint": False,
            "azimuth_start_degrees": 180.0,
            "coordinate_system": "x_forward_y_left_z_up",
            "intensity_encoding": "unit",
            "invalid_range_m": 0.0,
            "max_range_m": 100.0,
            "min_range_m": 5.0,
            "model_width": 1808,
            "model_width_transform": "circular_pad",
            "native_height": 128,
            "native_width": 3600,
            "return_selection": "nearest",
            "semantic_height": 128,
            "semantic_width": 1800,
            "sensor": "pandar128",
            "validity_threshold": 0.5,
        },
    }


def _rolling_model_config(*, joint: bool) -> dict[str, Any]:
    config = {
        "causal_training_strategy": "teacher_forcing",
        "video_temporal_causal": True,
        "joint_attn_implementation": "multiview",
        "teacher_forcing_kv_implementation": "multiview_maskless_kv",
        "teacher_forcing_frames_per_chunk": 3,
        "teacher_forcing_replay_policy": {
            "control_visibility": "causal",
            "controls_read_strict_past_clean_rgb": True,
            "clean_pass_causality": "chunk",
            "multiview_attention_scope": "decomposed",
            "decomposed_temporal_window_seconds": 0.4,
            "deduplicate_cross_view": True,
        },
        "multiview_attention": {
            "backend": "maskless",
            "deduplicate_cross_view": True,
            "mask": {"lidar_attends_captions": True},
        },
        "rolling_kv_cache_chunks": 2,
        "rolling_kv_sink_chunks": 1,
        "rolling_prompt_policy": "segmented",
        "rolling_text_sink_tokens": 4,
        "rolling_prompt_context_before": 0,
        "rolling_prompt_context_after": 0,
        "rolling_media_text_extent": None,
        "rolling_media_rope_scale": 1.0,
        "rolling_media_sink_age_cap_seconds": None,
        "rolling_text_position_mode": "fixed",
        "state_ch": 48,
        "action_gen": False,
        "diffusion_expert_config": {
            "num_view_embeddings": 12,
            "patch_spatial": 2,
            "lidar_patch_spatial_hw": 1,
            "unified_3d_mrope_temporal_modality_margin": 15000,
            "unified_3d_mrope_reset_spatial_ids": True,
            "base_fps": 30.0,
            "enable_fps_modulation": True,
        },
        "tokenizer": {"spatial_compression_factor": 16, "temporal_compression_factor": 4},
        "fixed_step_sampler_config": {"t_list": [1.0, 0.9375, 0.8333333333333334, 0.625], "sample_type": "sde"},
        "rectified_flow_inference_config": {"num_train_timesteps": 1000},
    }
    if joint:
        config.update(lidar_tokenizer=_lidar_tokenizer(), lidar_state_ch=128, lidar_fps=10.0)
    return config


def _checkpoint_tree(tmp_path: Path) -> Path:
    checkpoint_path = tmp_path / "checkpoints" / "iter_000003600" / "model"
    checkpoint_path.mkdir(parents=True)
    (checkpoint_path / "weights.distcp").write_bytes(b"checkpoint")
    return checkpoint_path


def _write_fake_safetensors(
    path: Path,
    *,
    joint: bool,
    extra: tuple[str, ...] = (),
    rig_shape: tuple[int, int] | None = (12, 4),
    lidar_patch_hw: tuple[int, int] = (1, 1),
) -> None:
    names = [
        "layers.0.self_attn.add_q_proj.weight",
        "layers.0.self_attn.add_k_proj.weight",
        "layers.0.self_attn.add_v_proj.weight",
        "layers.0.self_attn.to_add_out.weight",
        "layers.0.self_attn.norm_added_q.weight",
        "layers.0.self_attn.norm_added_k.weight",
        "layers.0.mlp_moe_gen.gate_proj.weight",
        "time_embedder.linear_1.weight",
        "proj_in.weight",
        "proj_out.weight",
        *extra,
    ]
    if joint:
        names.extend(["lidar_proj_in.weight", "lidar_proj_out.weight"])
    header = {name: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 0]} for name in names}
    header["proj_in.weight"]["shape"] = [4, 192]
    if joint:
        width = lidar_patch_hw[0] * lidar_patch_hw[1] * 128
        header["lidar_proj_in.weight"]["shape"] = [4, width]
        header["lidar_proj_out.weight"]["shape"] = [width, 4]
    if rig_shape is not None:
        header["rig_view_embed.weight"] = {"dtype": "BF16", "shape": list(rig_shape), "data_offsets": [0, 0]}
    encoded = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded)


def _fake_diffusers_dir(tmp_path: Path, *, joint: bool, extra: tuple[str, ...] = ()) -> Path:
    output = tmp_path / "diffusers"
    (output / "transformer").mkdir(parents=True)
    (output / "scheduler").mkdir()
    (output / "transformer" / "config.json").write_text(
        json.dumps(
            {
                "_class_name": "Cosmos3OmniTransformer",
                "joint_attn_implementation": "multiview",
                "video_temporal_causal": True,
                "temporal_compression_factor": 4,
                "latent_patch_size": 2,
                "latent_channel": 48,
                "base_fps": 30,
                "action_gen": False,
                "backbone_type": "cosmos3_multiview",
                "multiview": {"stale": True},
            }
        )
    )
    (output / "scheduler" / "scheduler_config.json").write_text(
        json.dumps(
            {
                "_class_name": "FlowMatchEulerDiscreteScheduler",
                "num_train_timesteps": 1000,
                "fixed_step_sampler_config": {"sample_type": "sde", "t_list": [1.0, 0.5]},
            }
        )
    )
    (output / "model_index.json").write_text(json.dumps({"_class_name": "Cosmos3MultiviewPipeline"}))
    (output / "config.json").write_text(json.dumps({"model_type": "cosmos3_omni", "per_view_captions": True}))
    _write_fake_safetensors(output / "transformer" / "diffusion_pytorch_model.safetensors", joint=joint, extra=extra)
    return output


@pytest.mark.parametrize("joint", [False, True])
def test_build_manifest_from_rolling_experiment(tmp_path: Path, joint: bool) -> None:
    checkpoint_path = _checkpoint_tree(tmp_path)
    manifest = build_sim_auto_manifest(
        _rolling_model_config(joint=joint),
        checkpoint_path=checkpoint_path,
        experiment=f"sim_auto_{'joint' if joint else 'rgb'}_stage3_sfdmd_mads_all",
    )
    assert manifest["checkpoint_iteration"] == 3600
    assert manifest["checkpoint_hash"] == sha256_checkpoint(checkpoint_path)
    assert manifest["chunk"] == {"frames_per_chunk": 3}
    assert manifest["ring"] == {"cache_chunks": 2, "sink_chunks": 1}
    assert manifest["replay"]["cross_view_past_window_seconds"] == 0.4
    assert manifest["prompt"]["text_sink_tokens"] == 4 and manifest["prompt"]["use_first_chunk_only"] is True
    assert manifest["mrope"]["base_fps"] == 30.0 and manifest["inference_defaults"]["fps"] == 30.0
    assert manifest["fixed_step_sampler_config"]["t_list"] == [1.0, 0.9375, 0.8333333333333334, 0.625]
    assert len(manifest["cameras"]) == 11
    rig = manifest["rig_view_embedding"]
    assert rig["num_embeddings"] == 12 and rig["lidar_id"] == 11
    assert set(rig["camera_ids"]) == set(manifest["cameras"])
    assert set(rig["camera_ids"].values()) == set(range(11))
    if joint:
        assert manifest["lidar"]["fps"] == 10.0 and manifest["lidar_latent_patch_size_hw"] == [1, 1]
        assert manifest["rgb"]["latent_patch_size"] == 2
        assert manifest["lidar"]["network_config"]["patch_size"] == [2, 2]
        assert manifest["lidar"]["streaming_context_frames"] == 21
        assert manifest["lidar"]["streaming_chunk_frames"] == 20
    else:
        assert manifest["lidar"] is None and manifest["lidar_latent_patch_size_hw"] is None
    assert validate_sim_auto_manifest(manifest) == manifest


@pytest.mark.parametrize("patch,expected", [(1, [1, 1]), ([1, 2], [1, 2]), ((2, 1), [2, 1]), (None, [2, 2])])
def test_lidar_diffusion_patch_is_independent_of_rgb_and_vae(tmp_path: Path, patch: Any, expected: list[int]) -> None:
    config = _rolling_model_config(joint=True)
    config["diffusion_expert_config"]["lidar_patch_spatial_hw"] = patch
    manifest = build_sim_auto_manifest(config, checkpoint_path=_checkpoint_tree(tmp_path), experiment="demo")
    assert manifest["lidar_latent_patch_size_hw"] == expected
    assert manifest["rgb"]["latent_patch_size"] == 2
    assert manifest["lidar"]["network_config"]["patch_size"] == [2, 2]
    output = _fake_diffusers_dir(tmp_path, joint=True)
    _write_fake_safetensors(
        output / "transformer" / "diffusion_pytorch_model.safetensors",
        joint=True,
        lidar_patch_hw=(expected[0], expected[1]),
    )
    apply_sim_auto_manifest(output, manifest)
    assert json.loads((output / "transformer" / "config.json").read_text())[SIM_AUTO_ARTIFACT_KEY] == manifest


def test_missing_lidar_diffusion_patch_preserves_legacy_rgb_fallback(tmp_path: Path) -> None:
    config = _rolling_model_config(joint=True)
    del config["diffusion_expert_config"]["lidar_patch_spatial_hw"]
    manifest = build_sim_auto_manifest(config, checkpoint_path=_checkpoint_tree(tmp_path), experiment="legacy")
    assert manifest["lidar_latent_patch_size_hw"] == [2, 2]


@pytest.mark.parametrize("patch", [0, -1, True, 1.5, "1", [1], [1, 2, 3], [1, 0], [1, False]])
def test_invalid_lidar_diffusion_patch_is_rejected(tmp_path: Path, patch: Any) -> None:
    config = _rolling_model_config(joint=True)
    config["diffusion_expert_config"]["lidar_patch_spatial_hw"] = patch
    with pytest.raises(ValueError, match="lidar_latent_patch_size_hw"):
        build_sim_auto_manifest(config, checkpoint_path=_checkpoint_tree(tmp_path), experiment="demo")


@pytest.mark.parametrize("projection", ["lidar_proj_in.weight", "lidar_proj_out.weight"])
def test_lidar_weights_must_match_manifest_patch(tmp_path: Path, projection: str) -> None:
    manifest = build_sim_auto_manifest(
        _rolling_model_config(joint=True), checkpoint_path=_checkpoint_tree(tmp_path), experiment="demo"
    )
    output = _fake_diffusers_dir(tmp_path, joint=True)
    weights_path = output / "transformer" / "diffusion_pytorch_model.safetensors"
    data = weights_path.read_bytes()
    header = json.loads(data[8:])
    # A 2x2 projection has four times the patch width of the current 1x1 model.
    header[projection]["shape"] = [4, 512] if projection == "lidar_proj_in.weight" else [512, 4]
    encoded = json.dumps(header).encode()
    weights_path.write_bytes(struct.pack("<Q", len(encoded)) + encoded)
    with pytest.raises(ValueError, match=projection):
        apply_sim_auto_manifest(output, manifest)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("rolling_kv_cache_chunks", None, "rolling inference overrides"),
        ("causal_training_strategy", "none", "teacher-forcing causal student"),
        ("video_temporal_causal", False, "video_temporal_causal=True"),
        ("joint_attn_implementation", "two_way", "joint_attn_implementation='multiview'"),
        ("rolling_prompt_policy", None, "rolling_prompt_policy='segmented'"),
        ("action_gen", True, "no action pathway"),
        ("fixed_step_sampler_config", None, "distilled student"),
    ],
)
def test_build_manifest_rejects_non_rolling_configs(tmp_path: Path, field: str, value, match: str) -> None:
    config = _rolling_model_config(joint=False)
    config[field] = value
    with pytest.raises(ValueError, match=match):
        build_sim_auto_manifest(config, checkpoint_path=_checkpoint_tree(tmp_path), experiment="demo")


def test_build_manifest_rejects_legacy_double_counting_policy(tmp_path: Path) -> None:
    config = _rolling_model_config(joint=False)
    config["teacher_forcing_replay_policy"]["deduplicate_cross_view"] = False
    with pytest.raises(ValueError, match="replay.deduplicate_cross_view"):
        build_sim_auto_manifest(config, checkpoint_path=_checkpoint_tree(tmp_path), experiment="demo")


def test_manifest_round_trip_and_discovery(tmp_path: Path) -> None:
    manifest = build_sim_auto_manifest(
        _rolling_model_config(joint=True), checkpoint_path=_checkpoint_tree(tmp_path), experiment="demo"
    )
    stage1 = tmp_path / "hf"
    write_sim_auto_manifest(manifest, stage1 / SIM_AUTO_MANIFEST_FILENAME)
    assert find_sim_auto_manifest(stage1) == stage1 / SIM_AUTO_MANIFEST_FILENAME
    assert load_sim_auto_manifest(stage1 / SIM_AUTO_MANIFEST_FILENAME) == manifest
    assert find_sim_auto_manifest(tmp_path / "missing") is None
    broken = copy.deepcopy(manifest)
    broken["ring"]["sink_chunks"] = 2
    with pytest.raises(ValueError, match="cache_chunks > sink_chunks"):
        validate_sim_auto_manifest(broken)


@pytest.mark.parametrize("joint", [False, True])
def test_apply_manifest_publishes_runtime_contract(tmp_path: Path, joint: bool) -> None:
    manifest = build_sim_auto_manifest(
        _rolling_model_config(joint=joint), checkpoint_path=_checkpoint_tree(tmp_path), experiment="demo"
    )
    output = _fake_diffusers_dir(tmp_path, joint=joint)
    (output / SIM_AUTO_MANIFEST_FILENAME).write_text("{}")
    apply_sim_auto_manifest(output, manifest)
    transformer = json.loads((output / "transformer" / "config.json").read_text())
    assert transformer[SIM_AUTO_ARTIFACT_KEY] == manifest
    assert transformer["backbone_type"] == "cosmos3_multiview" and "multiview" not in transformer
    scheduler = json.loads((output / "scheduler" / "scheduler_config.json").read_text())
    assert scheduler["fixed_step_sampler_config"]["t_list"] == manifest["fixed_step_sampler_config"]["t_list"]
    index = json.loads((output / "model_index.json").read_text())
    assert index["_class_name"] == SIM_AUTO_PIPELINE_CLASS
    assert index[f"_{SIM_AUTO_ARTIFACT_KEY}"]["checkpoint_iteration"] == 3600
    root = json.loads((output / "config.json").read_text())
    assert root[SIM_AUTO_ARTIFACT_KEY]["checkpoint_hash"] == manifest["checkpoint_hash"]
    record = json.loads((output / SIM_AUTO_ARTIFACT_FILENAME).read_text())
    assert record["manifest"] == manifest and "diffusion_pytorch_model.safetensors" in str(record["files"])
    assert not (output / SIM_AUTO_MANIFEST_FILENAME).exists()


def test_apply_manifest_rejects_contradicting_transformer_and_action_tensors(tmp_path: Path) -> None:
    manifest = build_sim_auto_manifest(
        _rolling_model_config(joint=False), checkpoint_path=_checkpoint_tree(tmp_path), experiment="demo"
    )
    output = _fake_diffusers_dir(tmp_path, joint=False)
    transformer_path = output / "transformer" / "config.json"
    transformer = json.loads(transformer_path.read_text())
    transformer["video_temporal_causal"] = False
    transformer_path.write_text(json.dumps(transformer))
    with pytest.raises(ValueError, match="contradicts the checkpoint-derived transformer config"):
        apply_sim_auto_manifest(output, manifest)
    transformer["video_temporal_causal"] = True
    transformer_path.write_text(json.dumps(transformer))
    _write_fake_safetensors(
        output / "transformer" / "diffusion_pytorch_model.safetensors", joint=False, extra=("action_proj_in.weight",)
    )
    with pytest.raises(ValueError, match="action tensors"):
        apply_sim_auto_manifest(output, manifest)


@pytest.mark.parametrize("rig_shape", [None, (11, 4), (12, 5)])
def test_apply_manifest_requires_matching_rig_weights(tmp_path: Path, rig_shape: tuple[int, int] | None) -> None:
    manifest = build_sim_auto_manifest(
        _rolling_model_config(joint=False), checkpoint_path=_checkpoint_tree(tmp_path), experiment="demo"
    )
    output = _fake_diffusers_dir(tmp_path, joint=False)
    _write_fake_safetensors(
        output / "transformer" / "diffusion_pytorch_model.safetensors", joint=False, rig_shape=rig_shape
    )
    with pytest.raises(ValueError, match="rig_view_embed.weight"):
        apply_sim_auto_manifest(output, manifest)


@pytest.mark.parametrize("num_embeddings", [None, 0])
@pytest.mark.parametrize("omit_metadata", [False, True])
def test_legacy_students_require_absent_rig_weights(
    tmp_path: Path, num_embeddings: int | None, omit_metadata: bool
) -> None:
    config = _rolling_model_config(joint=False)
    config["diffusion_expert_config"]["num_view_embeddings"] = num_embeddings
    manifest = build_sim_auto_manifest(config, checkpoint_path=_checkpoint_tree(tmp_path), experiment="legacy")
    assert manifest["rig_view_embedding"] is None
    if omit_metadata:
        del manifest["rig_view_embedding"]
    output = _fake_diffusers_dir(tmp_path, joint=False)
    with pytest.raises(ValueError, match="require rig_view_embedding metadata"):
        apply_sim_auto_manifest(output, manifest)
    _write_fake_safetensors(output / "transformer" / "diffusion_pytorch_model.safetensors", joint=False, rig_shape=None)
    apply_sim_auto_manifest(output, manifest)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("camera_ids", {}),
        ("lidar_id", 0),
        ("num_embeddings", True),
        ("unknown_field", 0),
    ],
)
def test_manifest_rejects_invalid_rig_metadata(tmp_path: Path, field: str, value: Any) -> None:
    manifest = build_sim_auto_manifest(
        _rolling_model_config(joint=False), checkpoint_path=_checkpoint_tree(tmp_path), experiment="demo"
    )
    manifest["rig_view_embedding"][field] = value
    with pytest.raises(ValueError, match="rig_view_embedding"):
        validate_sim_auto_manifest(manifest)


def test_apply_joint_manifest_requires_lidar_projections(tmp_path: Path) -> None:
    manifest = build_sim_auto_manifest(
        _rolling_model_config(joint=True), checkpoint_path=_checkpoint_tree(tmp_path), experiment="demo"
    )
    output = _fake_diffusers_dir(tmp_path, joint=False)
    with pytest.raises(ValueError, match="LiDAR input projection"):
        apply_sim_auto_manifest(output, manifest)
