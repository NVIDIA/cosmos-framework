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

"""The VAE work-sharing group size (``lb``) on the published loading path (RF-033-5 option A, part i).

legacy: ``packages/cosmos3/cosmos3/inference.py:OmniInference._get_parallelism_config`` sizes the group to one
inference replica, ``1 if use_separate_pipeline_vision_decode_gpu else cp_size * cfgp_size``, on the model's
``parallelism.vae_load_balance_group_size``; ``projects/cosmos3/cosmos3/models/omni_mot_model.py:
OmniMoTModel.set_up_parallelism`` hands that value to ``ParallelDims(lb=...)``. The route carries it the same way:
``load_mot_inference`` -> the resolved pipeline configuration -> ``load_mot_network`` -> ``_inference_parallel_dims``.
The partitioner that consumes the mesh is built with the multiview generation path (nothing on the route shares
work yet); this file only shows what the mesh the route builds would give it.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import attrs
import pytest
import torch

from cosmos_framework.inference.config.hf import pipeline_config_from_hf
from cosmos_framework.inference.loading import mot
from cosmos_framework.inference.loading import pipeline as loading
from cosmos_framework.inference.loading.integration_test import write_native_checkpoint
from cosmos_framework.inference.loading.mot import (
    DiffusersSnapshot,
    _inference_parallel_dims,
    load_mot_network,
)
from cosmos_framework.inference.loading.mot_test import _write_snapshot_metadata
from cosmos_framework.inference.optimization.vae_compile import VisionCodecOptions

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _metadata_snapshot(tmp_path: Path) -> DiffusersSnapshot:
    _write_snapshot_metadata(tmp_path)
    return DiffusersSnapshot.from_pretrained(tmp_path)


@pytest.mark.parametrize(
    ("cp_size", "cfgp_size", "separate_vae_gpu", "expected"),
    [
        (1, 1, False, 1),
        (2, 1, False, 2),
        (1, 2, False, 2),
        (2, 2, False, 4),
        (2, 1, True, 1),
        (2, 2, True, 1),
    ],
)
def test_load_mot_inference_sizes_the_vae_work_sharing_group_as_the_original_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cp_size: int, cfgp_size: int, separate_vae_gpu: bool, expected: int
) -> None:
    # legacy: inference.py:OmniInference._get_parallelism_config -- replica_size = cp_size * cfgp_size;
    # vae_load_balance_group_size = 1 if use_separate_pipeline_vision_decode_gpu else replica_size.
    snapshot = _metadata_snapshot(tmp_path)
    (tmp_path / "scheduler").mkdir()
    (tmp_path / "scheduler" / "scheduler_config.json").write_text("{}")
    monkeypatch.setattr(loading.DiffusersSnapshot, "from_pretrained", classmethod(lambda cls, *a, **k: snapshot))
    monkeypatch.setattr(loading, "resolve_public_model", lambda source: source)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 16)  # the separate-GPU check runs before the load
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        loading,
        "build_mot_executor_from_hf",
        lambda snapshot, **kwargs: captured.update(snapshot=snapshot, **kwargs) or "executor",
    )
    options = VisionCodecOptions(use_separate_pipeline_vision_decode_gpu=True) if separate_vae_gpu else None
    assert (
        loading.load_mot_inference(
            tmp_path, device="cpu", cp_size=cp_size, cfgp_size=cfgp_size, vision_codec=options, output_dir=tmp_path
        )
        == "executor"
    )
    assert captured["config"].parallelism.vae_load_balance_group_size == expected
    assert captured["config"].parallelism.enable_inference_mode is True
    # The degrees themselves still travel as the component loader's keywords, not through the configuration.
    assert captured["component_loader"].keywords["cp_size"] == cp_size
    assert captured["component_loader"].keywords["cfgp_size"] == cfgp_size


def test_pipeline_config_from_hf_writes_only_the_group_size_beside_the_inference_mode(tmp_path: Path) -> None:
    snapshot = _metadata_snapshot(tmp_path)
    default = pipeline_config_from_hf(snapshot.config, snapshot.transformer, snapshot.vae)
    assert default.parallelism.vae_load_balance_group_size == 1  # the shared default: no sharing
    sized = pipeline_config_from_hf(snapshot.config, snapshot.transformer, snapshot.vae, vae_load_balance_group_size=4)
    assert sized.parallelism.vae_load_balance_group_size == 4
    assert sized.parallelism.enable_inference_mode is True
    default.parallelism.vae_load_balance_group_size = 4
    assert attrs.asdict(sized) == attrs.asdict(default)


def test_inference_mesh_carries_the_vae_work_sharing_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    dims = _inference_parallel_dims(torch.device("cuda"), dp_shard_size=1, cp_size=2, cfgp_size=2, lb=4)
    assert dims is not None
    assert (dims.dp_shard, dims.dp_replicate, dims.cp, dims.cfgp, dims.lb) == (1, 4, 2, 2, 4)
    assert dims.lb_enabled and dims.enable_inference_mode
    assert dims._meshes == {}
    # The pre-existing call form (no group) builds the mesh it always did.
    before = _inference_parallel_dims(torch.device("cuda"), dp_shard_size=1, cp_size=2, cfgp_size=2)
    assert before is not None
    assert (before.lb, before.lb_enabled) == (1, False)
    # The mesh refuses a group that does not tile the world; the loader does not clamp it.
    with pytest.raises(ValueError, match="lb"):
        _inference_parallel_dims(torch.device("cuda"), dp_shard_size=1, cp_size=2, cfgp_size=1, lb=3)


def test_single_rank_loading_stays_without_a_mesh_whatever_the_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: pytest.fail("consulted the process group"))
    assert _inference_parallel_dims(torch.device("cpu"), dp_shard_size=1, cp_size=1, cfgp_size=1, lb=1) is None
    assert _inference_parallel_dims(torch.device("cpu"), dp_shard_size=1, cp_size=1, cfgp_size=1) is None


def test_load_mot_network_reads_the_group_size_from_the_pipeline_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # legacy: omni_mot_model.py:OmniMoTModel.set_up_parallelism -- lb=self.config.parallelism.vae_load_balance_group_size.
    write_native_checkpoint(tmp_path)
    snapshot = DiffusersSnapshot.from_pretrained(tmp_path)
    recorded: list[dict[str, Any]] = []

    def record(device: torch.device, **kwargs: Any) -> None:
        recorded.append(kwargs)
        return None

    monkeypatch.setattr(mot, "_inference_parallel_dims", record)
    load_mot_network(tmp_path, device="cpu")
    config = pipeline_config_from_hf(snapshot.config, snapshot.transformer, snapshot.vae, vae_load_balance_group_size=2)
    load_mot_network(snapshot, device="cpu", pipeline_config=config)
    assert [entry["lb"] for entry in recorded] == [1, 2]
    assert all(
        set(entry) == {"dp_shard_size", "cp_size", "cfgp_size", "lb", "fsdp_separate_reasoner_mlp"}
        for entry in recorded
    )
    assert [entry["fsdp_separate_reasoner_mlp"] for entry in recorded] == [False, False]


def test_the_mesh_the_route_builds_would_give_one_partitioner_per_replica(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.data.generator.conditioning.replica_partition import ReplicaPartitioner

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    # One rank: no mesh, hence nothing to share (``from_parallel_dims(None)``).
    single = _inference_parallel_dims(torch.device("cpu"), dp_shard_size=1, cp_size=1, cfgp_size=1, lb=1)
    assert single is None and ReplicaPartitioner.from_parallel_dims(single, device="cpu") is None

    def mesh(size: int, rank: int) -> SimpleNamespace:
        # Stands in for the DeviceMesh ``build_meshes`` allocates over a live process group.
        return SimpleNamespace(size=lambda: size, get_local_rank=lambda: rank, get_group=lambda: f"group of {size}")

    # The route's value, lb = cp * cfgp: the lb group is exactly one replica, so a partitioner of that size is built.
    dims = _inference_parallel_dims(torch.device("cuda"), dp_shard_size=1, cp_size=2, cfgp_size=1, lb=2)
    assert dims is not None
    dims._meshes = {"cp": mesh(2, 1), "lb": mesh(2, 1)}
    partitioner = ReplicaPartitioner.from_parallel_dims(dims, device="cpu")
    assert partitioner is not None
    assert (partitioner.group_size, partitioner.group_rank, partitioner.group) == (2, 1, "group of 2")
    # The separate-VAE-GPU value, lb = 1: no lb mesh, no partitioner (the replica's first rank owns the VAE alone).
    separate = _inference_parallel_dims(torch.device("cuda"), dp_shard_size=1, cp_size=2, cfgp_size=1, lb=1)
    assert separate is not None
    separate._meshes = {"cp": mesh(2, 1)}
    assert ReplicaPartitioner.from_parallel_dims(separate, device="cpu") is None
