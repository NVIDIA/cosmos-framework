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

"""The public multiview publication's root ``model.config`` facts reach the shared MoT schema (RF-032-MV MV1).

``nvidia/Cosmos3-Nano-Transfer-Auto`` (Hub main b8dcc2f7) keeps ``joint_attn_implementation``, ``multiview_attention``,
``diffusion_expert_config.{num_view_embeddings, lidar_patch_spatial_hw}`` and ``lidar_state_ch`` under the root
``model.config`` block, not in ``transformer/config.json``; the original instantiates ``model.config`` wholesale and
upgrades a saved ``multiview_attention`` in place (``omni_mot_model.py:337``). The fixtures are the snapshot's own
``config.json`` and ``transformer/config.json``; the deleted revision da7c96b8 carries the earlier
``decomposed_temporal_window_seconds`` form (its ``transformer/config.json`` is not cached, the b8dcc2f7 one stands in);
base Nano e59a53c2 pins that a publication without these facts composes exactly as before.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import attrs
import pytest

from cosmos_framework.configs.base.defaults.multiview_attention import MultiviewAttentionConfig
from cosmos_framework.inference.config.hf import pipeline_config_from_hf
from cosmos_framework.runtime.manifests.mot_hf import published_model_family
from cosmos_framework.trainer.pipelines.mot.config import DiffusionExpertConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

FIXTURES = Path(__file__).with_name("tests") / "fixtures"
TRANSFER_AUTO = "Cosmos3-Nano-Transfer-Auto.b8dcc2f7"
TRANSFER_AUTO_DELETED_REVISION = "Cosmos3-Nano-Transfer-Auto.da7c96b8"
NANO = "Cosmos3-Nano.e59a53c2"


def _published(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.config.json").read_text(encoding="utf-8"))


def _transformer(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.transformer.config.json").read_text(encoding="utf-8"))


def test_public_multiview_snapshot_composes_its_root_model_config_into_the_shared_schema() -> None:
    published, transformer = _published(TRANSFER_AUTO), _transformer(TRANSFER_AUTO)
    assert transformer["backbone_type"] == "cosmos3_multiview"
    assert "joint_attn_implementation" not in transformer and "multiview_attention" not in transformer
    before = deepcopy((published, transformer))
    config = pipeline_config_from_hf(published, transformer)
    assert (published, transformer) == before

    assert config.joint_attn_implementation == "multiview"
    assert config.diffusion_expert_config.num_view_embeddings == 12
    assert config.diffusion_expert_config.lidar_patch_spatial_hw == 1
    assert config.lidar_state_ch == 128
    # D6: the LiDAR tokenizer is never composed on the route (HF-only weights; the publication names an S3 placeholder).
    assert config.lidar_tokenizer is None

    multiview = config.multiview_attention
    assert isinstance(multiview, MultiviewAttentionConfig)
    assert multiview.backend == "maskless"
    assert multiview.geometry_position_encoding == "baseline"
    # RF-056 sync 4: main 4eb6d6044f6 removed the maskless band settings. The snapshot's (other_views keys, radius 0,
    # no frame zero) request no expansion, so the saved-config upgrade drops them, and the cross-view action rules
    # that 4eb6d6044f6 moved into the mask keep their defaults.
    assert not hasattr(multiview, "maskless_cross_view_band_keys")
    assert multiview.mask.cross_view.sensor_attends_action is False
    assert multiview.mask.cross_view.action_attends_action is False
    assert multiview.mask.attention_scope == "decomposed"
    # The publication sets the removed control_attends_sensor switch; the upgrade drops it, the edge being always on.
    assert not hasattr(multiview.mask, "control_attends_sensor")
    assert multiview.mask.lidar_attends_captions is True
    assert multiview.mask.cross_view.temporal_window_bounds == (-0.4, 0.0)
    assert multiview.mask.cross_view.attends_first_frame is False
    assert not hasattr(multiview.mask, "same_view_temporal_window")

    assert published_model_family(published, transformer) == "qwen3_vl"
    assert config.vlm_config.model_instance["family"] == "qwen3_vl"


def test_deleted_revision_multiview_attention_upgrades_to_the_published_form() -> None:
    current = pipeline_config_from_hf(_published(TRANSFER_AUTO), _transformer(TRANSFER_AUTO))
    saved = _published(TRANSFER_AUTO_DELETED_REVISION)
    block = saved["model"]["config"]["multiview_attention"]
    assert block["deduplicate_cross_view"] is True
    assert block["mask"]["decomposed_temporal_window_seconds"] == [-0.4, 0.0]
    assert "cross_view_temporal_window" not in block["mask"] and "same_view_temporal_window" not in block["mask"]

    upgraded = pipeline_config_from_hf(saved, _transformer(TRANSFER_AUTO))
    assert attrs.asdict(upgraded.multiview_attention) == attrs.asdict(current.multiview_attention)
    assert upgraded.multiview_attention.mask.cross_view.temporal_window_bounds == (-0.4, 0.0)
    assert upgraded.multiview_attention.mask.cross_view.attends_first_frame is False
    assert (upgraded.joint_attn_implementation, upgraded.lidar_state_ch) == ("multiview", 128)
    assert upgraded.diffusion_expert_config.num_view_embeddings == 12


def test_transformer_and_root_joint_attention_declarations_must_agree() -> None:
    published, transformer = _published(TRANSFER_AUTO), _transformer(TRANSFER_AUTO)
    transformer["joint_attn_implementation"] = "two_way"
    with pytest.raises(ValueError, match="joint_attn_implementation"):
        pipeline_config_from_hf(published, transformer)
    transformer["joint_attn_implementation"] = "multiview"
    assert pipeline_config_from_hf(published, transformer).joint_attn_implementation == "multiview"


def test_base_nano_composition_is_unchanged_by_the_multiview_hooks() -> None:
    published, transformer = _published(NANO), _transformer(NANO)
    settings = published["model"]["config"]
    assert "multiview_attention" not in settings and "lidar_state_ch" not in settings
    assert settings["joint_attn_implementation"] == transformer["joint_attn_implementation"] == "two_way"
    assert "num_view_embeddings" not in settings["diffusion_expert_config"]

    nano = pipeline_config_from_hf(published, transformer)
    assert nano.joint_attn_implementation == "two_way"
    assert nano.diffusion_expert_config.num_view_embeddings == 0
    assert nano.diffusion_expert_config.lidar_patch_spatial_hw is None
    assert nano.lidar_state_ch is None
    assert attrs.asdict(nano.multiview_attention) == attrs.asdict(MultiviewAttentionConfig())

    # Every multiview root key is inert for Nano: the same result without any of them. The root diffusion_expert_config block
    # is NOT inert since F12 (2026-10-30): the original instantiates it wholesale, so it wins over the transformer metadata
    # wherever the two disagree -- asserted key by key below instead.
    reduced = deepcopy(published)
    for key in ("joint_attn_implementation", "multiview_attention", "lidar_state_ch"):
        reduced["model"]["config"].pop(key, None)
    assert attrs.asdict(pipeline_config_from_hf(reduced, transformer)) == attrs.asdict(nano)
    # Every root key the class declares is instantiated verbatim (F12). The exporter-era keys with no field in either tree's
    # DiffusionExpertConfig (position_embedding_type, rope_*_extrapolation_ratio) are ignored, as the original's loader ignores them.
    fields = attrs.fields_dict(DiffusionExpertConfig)
    root_expert = {key: value for key, value in settings["diffusion_expert_config"].items() if not key.startswith("_")}
    assert set(root_expert) - set(fields) == {
        "position_embedding_type",
        "rope_h_extrapolation_ratio",
        "rope_t_extrapolation_ratio",
        "rope_w_extrapolation_ratio",
    }
    for key, value in root_expert.items():
        if key in fields:
            assert getattr(nano.diffusion_expert_config, key) == value, key


def test_a_snapshot_of_the_removed_multiview_action_conditioning_layout_is_refused() -> None:
    """Transfer-Auto publishes ``multiview_action_conditioning: null`` and composes as above; a snapshot that sets the removed
    separate-camera layout, or selects its ``multiview_threeway_kv`` students, is refused by name."""
    published, transformer = _published(TRANSFER_AUTO), _transformer(TRANSFER_AUTO)
    assert published["model"]["config"]["multiview_action_conditioning"] is None
    conditioned = deepcopy(published)
    conditioned["model"]["config"]["multiview_action_conditioning"] = {
        "view_code_start": 59,
        "view_codes": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
    }
    with pytest.raises(ValueError, match="multiview_action_conditioning is set"):
        pipeline_config_from_hf(conditioned, transformer)
    threeway = deepcopy(published)
    threeway["model"]["config"]["teacher_forcing_kv_implementation"] = "multiview_threeway_kv"
    with pytest.raises(ValueError, match="'multiview_threeway_kv' was removed"):
        pipeline_config_from_hf(threeway, transformer)
