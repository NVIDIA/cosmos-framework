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

"""Surround radar under FSDP2: a rank with no radar in its pack still reaches the per-sensor embedding."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import fully_shard

from cosmos_framework.data.sequence_packing import ModalityData, PackedSequence
from cosmos_framework.model.mot.network import Cosmos3VFMNetworkConfig
from cosmos_framework.model.mot.network_local_input_test import _grid
from cosmos_framework.model.mot.network_local_projection_test import _IdentityLanguageModel
from cosmos_framework.runtime.manifests.mot import build_cosmos3_vfm_network as Cosmos3VFMNetwork


def _pack(*, with_radar: bool) -> PackedSequence:
    """A text + camera sample; with radar, one front [map, radar] pair and one corner pair after the camera."""
    vision = _grid(2, [(2, 1, 2)], [[1]])
    radar: ModalityData | None = None
    length = 6
    if with_radar:
        radar = _grid(6, [(1, 1, 2)] * 4, [[], [0], [], [0]])
        length = 14
    return PackedSequence(
        sample_lens=[length],
        split_lens=[2, length - 2],
        attn_modes=["causal", "full"],
        sequence_length=length,
        text_ids=torch.tensor([0, 1]),  # [2]
        text_indexes=torch.arange(2),  # [2]
        position_ids=torch.arange(length).expand(3, -1).clone(),  # [3,N]
        vision=vision,
        radar=radar,
        num_radar_items_per_sample=[4] if with_radar else None,
        radar_item_sensor_slots=[0, 0, 1, 1] if with_radar else None,
    )


def _radar_on_one_rank(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        mesh = dist.device_mesh.init_device_mesh("cpu", (2,))
        torch.manual_seed(1975)
        backbone = _IdentityLanguageModel()
        network = Cosmos3VFMNetwork(
            backbone,
            Cosmos3VFMNetworkConfig(
                vlm_config=backbone.config,
                latent_channel_size=2,
                latent_patch_size=1,
                radar_latent_channel_size=2,
                radar_sensor_embedding_slots=3,
            ),
        )
        assert hasattr(network, "radar_sensor_embed")
        fully_shard(network, mesh=mesh)
        # Rank 0 packs radar (front + one corner), rank 1 packs a camera-only sample.
        outputs = network(_pack(with_radar=rank == 0))
        loss = sum(item.square().mean() for name in ("preds_vision", "preds_radar") for item in outputs[name])  # []
        loss.backward()
        grad = network.radar_sensor_embed.weight.grad  # DTensor shard of [S,D]
        assert grad is not None, rank
        # The reduce-scatter averages rank 0's real gradient with rank 1's zero: rows 0 and 1 (front, corner)
        # move, row 2 (no item of that sensor anywhere) stays zero.
        full = grad.full_tensor()  # [3,D]
        assert full[:2].abs().sum(dim=-1).gt(0).all(), full
        assert full[2].eq(0).all(), full
    finally:
        dist.destroy_process_group()


@pytest.mark.L0
@pytest.mark.CPU
def test_a_radar_free_rank_reaches_the_sensor_embedding_under_fsdp(tmp_path: Path) -> None:
    pytest.importorskip("transformers", reason="Cosmos3 network tests require transformers.")
    mp.spawn(_radar_on_one_rank, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)
