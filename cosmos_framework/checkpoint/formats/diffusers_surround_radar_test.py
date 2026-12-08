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

"""Surround radar's per-sensor embedding (``radar_sensor_embed.weight``) is published and loaded under its own name."""

from __future__ import annotations

from pathlib import Path

import pytest

from cosmos_framework.checkpoint.formats.diffusers import (
    DiffusersSnapshot,
    _diffusers_to_net_key,
    _is_loadable_diffusers_net_key,
    load_diffusers_weights,
)
from cosmos_framework.checkpoint.formats.diffusers_export import _network_to_diffusers_key

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_NAME = "radar_sensor_embed.weight"


def test_the_sensor_embedding_keeps_its_name_both_ways() -> None:
    assert _network_to_diffusers_key(_NAME) == _NAME
    for prefix in ("", "transformer.", "model.net."):
        assert _diffusers_to_net_key(prefix + _NAME, "transformer/a.safetensors") == _NAME
    assert _is_loadable_diffusers_net_key(_NAME)
    # Under a non-model component it is not a model tensor, like every other row.
    assert _diffusers_to_net_key(_NAME, "vae/a.safetensors") is None


def test_the_sensor_embedding_loads_into_a_surround_network(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    model = torch.nn.Module()
    model.radar_sensor_embed = torch.nn.Embedding(5, 4)
    model.vae2llm = torch.nn.Linear(3, 4)
    tensors = {
        _NAME: torch.arange(20, dtype=torch.float32).reshape(5, 4),  # [S,D]: front + four corners
        "proj_in.weight": torch.full((4, 3), 2.0),
        "proj_in.bias": torch.tensor([1.0, 2.0, 3.0, 4.0]),
    }
    (tmp_path / "transformer").mkdir()
    save_file(tensors, tmp_path / "transformer/a.safetensors")
    snapshot = DiffusersSnapshot(tmp_path, {}, {}, {}, dict.fromkeys(tensors, "transformer/a.safetensors"))
    assert load_diffusers_weights(model, snapshot) == frozenset({_NAME, "vae2llm.weight", "vae2llm.bias"})
    torch.testing.assert_close(model.radar_sensor_embed.weight, tensors[_NAME], rtol=0, atol=0)


def test_a_surround_network_round_trips_through_the_published_names(tmp_path: Path) -> None:
    """Every tensor of a real 5-sensor surround network (radar heads and sensor embedding included) is published by
    the export name map and loaded back by the strict loader, unchanged."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers", reason="Cosmos3 network tests require transformers.")
    from safetensors.torch import save_file

    from cosmos_framework.model.mot.network import Cosmos3VFMNetworkConfig
    from cosmos_framework.model.mot.network_local_projection_test import _IdentityLanguageModel
    from cosmos_framework.runtime.manifests.mot import build_cosmos3_vfm_network

    def network(seed: int) -> torch.nn.Module:
        torch.manual_seed(seed)
        backbone = _IdentityLanguageModel()
        return build_cosmos3_vfm_network(
            backbone,
            Cosmos3VFMNetworkConfig(
                vlm_config=backbone.config,
                latent_channel_size=2,
                latent_patch_size=1,
                radar_latent_channel_size=2,
                radar_sensor_embedding_slots=5,
            ),
        )

    source, destination = network(1), network(2)
    published = {_network_to_diffusers_key(name): tensor.contiguous() for name, tensor in source.state_dict().items()}
    assert None not in published
    assert {name for name in published if "radar" in name} == {
        "radar_proj_in.weight",
        "radar_proj_in.bias",
        "radar_proj_out.weight",
        "radar_proj_out.bias",
        _NAME,
    }
    (tmp_path / "transformer").mkdir()
    save_file(published, tmp_path / "transformer/a.safetensors")
    snapshot = DiffusersSnapshot(tmp_path, {}, {}, {}, dict.fromkeys(published, "transformer/a.safetensors"))
    load_diffusers_weights(destination, snapshot)
    expected = source.state_dict()
    for name, tensor in destination.state_dict().items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)
