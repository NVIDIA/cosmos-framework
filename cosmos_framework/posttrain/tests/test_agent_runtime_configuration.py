# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Runtime image identity for local launchers and already running containers."""

from pathlib import Path

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.config import RuntimeConfig

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
PINNED_IMAGE = "registry.example.com/team/runtime@sha256:" + "a" * 64


def test_runtime_accepts_a_local_image_or_immutable_registry_reference(tmp_path: Path) -> None:
    local = tmp_path / "runtime.sqsh"
    local.touch()
    for image in (str(local), PINNED_IMAGE):
        config = RuntimeConfig(image=image, model_path=str(tmp_path))
        assert config.image == image


@pytest.mark.parametrize(
    "image", ["registry.example.com/team/runtime:latest", PINNED_IMAGE[:-1], "/missing/image.sqsh"]
)
def test_runtime_rejects_unpinned_or_missing_images(tmp_path: Path, image: str) -> None:
    with pytest.raises(ValueError, match=r"runtime.image"):
        RuntimeConfig(image=image, model_path=str(tmp_path))


def test_registry_image_still_requires_the_model_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"runtime.model_path"):
        RuntimeConfig(image=PINNED_IMAGE, model_path=str(tmp_path / "missing-model"))
