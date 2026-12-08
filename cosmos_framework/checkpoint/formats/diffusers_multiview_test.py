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

"""The multiview publication's tensors reach their canonical VFM names; its backbone row resolves the family.

``nvidia/Cosmos3-Nano-Transfer-Auto`` (b8dcc2f7) ships ``rig_view_embed.weight`` and ``lidar_proj_{in,out}.{weight,bias}``
among 809 transformer tensors. The rows mirror ``packages/cosmos3/cosmos3/model.py`` on main 09e71fb667f (:92-93, :134-143);
the weight map here is a minimal synthesized index (the five tensors plus ordinary ones), not the 88 KB publication index.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.checkpoint.formats.diffusers import (
    DiffusersSnapshot,
    _diffusers_to_net_key,
    _is_loadable_diffusers_net_key,
    load_diffusers_weights,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

MULTIVIEW_TENSORS: dict[str, str] = {
    "rig_view_embed.weight": "rig_view_embed.weight",
    "lidar_proj_in.weight": "lidar2llm.weight",
    "lidar_proj_in.bias": "lidar2llm.bias",
    "lidar_proj_out.weight": "llm2lidar.weight",
    "lidar_proj_out.bias": "llm2lidar.bias",
}
ORDINARY_TENSORS: dict[str, str] = {
    "proj_in.weight": "vae2llm.weight",
    "embed_tokens.weight": "language_model.model.embed_tokens.weight",
    "layers.0.self_attn.to_q.weight": "language_model.model.layers.0.self_attn.q_proj.weight",
    "time_embedder.linear_1.bias": "time_embedder.mlp.0.bias",
}
SHARD = "transformer/diffusion_pytorch_model-00001-of-00001.safetensors"


def _write_multiview_metadata(path: Path, *, backbone_type: str = "cosmos3_multiview") -> None:
    (path / "transformer").mkdir(exist_ok=True)
    (path / "vae").mkdir(exist_ok=True)
    files: dict[str, Any] = {
        "config.json": {
            "model_type": "cosmos3_omni",
            "text_config": {"model_type": "qwen3_vl_text"},
            "vision_config": {},
        },
        "transformer/config.json": {
            "_class_name": "Cosmos3OmniTransformer",
            "backbone_type": backbone_type,
            "latent_channel": 2,
            "latent_patch_size": 2,
            "patch_latent_dim": 8,
        },
        "vae/config.json": {"z_dim": 2},
        "model.safetensors.index.json": {
            "weight_map": {name: SHARD for name in (*MULTIVIEW_TENSORS, *ORDINARY_TENSORS)}
        },
    }
    for name, value in files.items():
        (path / name).write_text(json.dumps(value), encoding="utf-8")


@pytest.mark.parametrize("source,destination", sorted(MULTIVIEW_TENSORS.items()))
def test_multiview_tensors_map_to_their_canonical_names(source: str, destination: str) -> None:
    for prefix in ("", "transformer.", "model.net."):
        assert _diffusers_to_net_key(prefix + source, "transformer/a.safetensors") == destination
    assert _is_loadable_diffusers_net_key(destination)
    # The component drop rules are unchanged: the same names under a non-model component are not model tensors.
    assert _diffusers_to_net_key(source, "vae/a.safetensors") is None


def test_multiview_publication_index_has_a_canonical_mapping_for_every_tensor(tmp_path: Path) -> None:
    _write_multiview_metadata(tmp_path)
    snapshot = DiffusersSnapshot.from_pretrained(tmp_path)
    assert snapshot.family == "qwen3_vl"
    mapped = {name: _diffusers_to_net_key(name, shard) for name, shard in snapshot.weight_map.items()}
    assert mapped == MULTIVIEW_TENSORS | ORDINARY_TENSORS


def test_multiview_tensors_load_into_a_network_that_owns_them(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    model = torch.nn.Module()
    model.rig_view_embed = torch.nn.Embedding(12, 4)
    model.lidar2llm = torch.nn.Linear(3, 4)
    model.llm2lidar = torch.nn.Linear(4, 3)
    tensors = {
        "rig_view_embed.weight": torch.arange(48, dtype=torch.float32).reshape(12, 4),
        "lidar_proj_in.weight": torch.full((4, 3), 2.0),
        "lidar_proj_in.bias": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        "lidar_proj_out.weight": torch.full((3, 4), -1.0),
        "lidar_proj_out.bias": torch.tensor([5.0, 6.0, 7.0]),
    }
    (tmp_path / "transformer").mkdir()
    save_file(tensors, tmp_path / "transformer/a.safetensors")
    snapshot = DiffusersSnapshot(tmp_path, {}, {}, {}, dict.fromkeys(tensors, "transformer/a.safetensors"))
    loaded = load_diffusers_weights(model, snapshot)
    assert loaded == frozenset(MULTIVIEW_TENSORS.values())
    state = model.state_dict()
    for source, destination in MULTIVIEW_TENSORS.items():
        torch.testing.assert_close(state[destination], tensors[source], rtol=0, atol=0)


def test_unknown_publication_backbone_is_still_rejected(tmp_path: Path) -> None:
    _write_multiview_metadata(tmp_path, backbone_type="cosmos3_multiview_v2")
    with pytest.raises(ValueError, match="Unsupported publication architecture"):
        DiffusersSnapshot.from_pretrained(tmp_path)
