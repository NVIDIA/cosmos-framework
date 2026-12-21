# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The optional stream-boundary release policy is confined to IPC weight edges."""

from pathlib import Path

import pytest

from cosmos_framework.posttrain.comm.transfer.movers import resolve_mover
from cosmos_framework.posttrain.comm.weight_transfer import WeightSync
from cosmos_framework.posttrain.roles.rollout.serving.config import RuntimeConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("release", [False, True])
def test_ipc_weight_sync_exposes_its_release_handshake(release: bool) -> None:
    mover = resolve_mover(relationship="same_gpu", plane="weight", capability="tensor", release_after_sync=release)
    assert WeightSync(mover).releases_staged_after_sync() is release


@pytest.mark.parametrize(
    ("relationship", "plane"), [("same_process", "data"), ("same_process", "weight"), ("cross_device", "weight")]
)
def test_release_is_refused_for_another_memory_owner(relationship: str, plane: str) -> None:
    with pytest.raises(ValueError, match="release_after_sync"):
        resolve_mover(relationship=relationship, plane=plane, capability="tensor", release_after_sync=True)


def test_release_policy_refuses_an_untyped_flag(tmp_path: Path) -> None:
    image = "registry.example.com/team/runtime@sha256:" + "a" * 64
    with pytest.raises(ValueError, match="runtime.release_weight_staging"):
        RuntimeConfig(image=image, model_path=str(tmp_path), release_weight_staging="yes")
    with pytest.raises(ValueError, match="release_after_sync must be a bool"):
        resolve_mover(relationship="same_gpu", plane="weight", capability="tensor", release_after_sync=1)


def test_runtime_release_policy_requires_the_colocated_handoff(tmp_path: Path) -> None:
    image = "registry.example.com/team/runtime@sha256:" + "a" * 64
    with pytest.raises(ValueError, match="runtime.release_weight_staging"):
        RuntimeConfig(image=image, model_path=str(tmp_path), release_weight_staging=True)
    config = RuntimeConfig(
        image=image, model_path=str(tmp_path), weight_updates=True, sleep_level=2, release_weight_staging=True
    )
    assert config.release_weight_staging
