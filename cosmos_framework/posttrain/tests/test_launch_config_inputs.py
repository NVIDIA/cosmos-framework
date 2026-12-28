# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from importlib import metadata

import pytest

from cosmos_framework.posttrain.configs.grpo_qwen3b_gsm8k_public_4gpu import make_config
from cosmos_framework.posttrain.entrypoints.grpo import _uses_served_rollout
from cosmos_framework.posttrain.utils.launch_multinode import resolve_config

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("missing", ["container_image", "container_mounts", "account", "partition"])
def test_launch_requires_operator_selected_execution_settings(monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    for key in (
        "POSTTRAIN_CONTAINER_IMAGE",
        "POSTTRAIN_CONTAINER_MOUNTS",
        "POSTTRAIN_SLURM_ACCOUNT",
        "SBATCH_ACCOUNT",
        "POSTTRAIN_SLURM_PARTITION",
    ):
        monkeypatch.delenv(key, raising=False)
    settings = {
        "container_image": "example/runtime:latest",
        "container_mounts": "/data:/data",
        "account": "example-account",
        "partition": "example-partition",
    }
    settings.pop(missing)
    with pytest.raises(ValueError, match="required|no container image"):
        resolve_config(**settings)


def test_launch_accepts_environment_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTTRAIN_CONTAINER_IMAGE", "example/runtime:latest")
    monkeypatch.setenv("POSTTRAIN_CONTAINER_MOUNTS", "/data:/data")
    monkeypatch.setenv("POSTTRAIN_SLURM_ACCOUNT", "example-account")
    monkeypatch.setenv("POSTTRAIN_SLURM_PARTITION", "example-partition")
    config = resolve_config()
    assert (config.account, config.partition, config.container_mounts) == (
        "example-account",
        "example-partition",
        "/data:/data",
    )


def test_public_grpo_selects_local_rollout(monkeypatch):
    config = make_config()
    monkeypatch.setattr(metadata, "version", lambda name: "0.23.0+cu130" if name == "vllm" else "2.54.0")
    assert not _uses_served_rollout(config, config.rl, None)
    config.inprocess_rollout = False
    assert _uses_served_rollout(config, config.rl, None)


@pytest.mark.parametrize(
    ("section", "field", "value", "error"),
    [
        ("grid", "gpu_placement", "disaggregated", "synchronous colocated"),
        ("grid", "ranks", 2, "grid.ranks"),
        ("rl", "max_weight_staleness", 1, "synchronous colocated"),
        ("rollout", "service_config", "service.yaml", "service"),
        ("rollout", "enable_prefix_caching", True, "prefix_caching"),
    ],
)
def test_public_grpo_rejects_served_settings(section, field, value, error):
    config = make_config()
    setattr(getattr(config, section), field, value)
    with pytest.raises(ValueError, match=error):
        _uses_served_rollout(config, config.rl, None)


def test_public_grpo_requires_installed_runtime(monkeypatch):
    config = make_config()

    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", missing)
    with pytest.raises(ValueError, match="Ray and vLLM"):
        _uses_served_rollout(config, config.rl, None)
    monkeypatch.setattr(metadata, "version", lambda _: "0.22.0")
    with pytest.raises(ValueError, match="locked vLLM"):
        _uses_served_rollout(config, config.rl, None)
