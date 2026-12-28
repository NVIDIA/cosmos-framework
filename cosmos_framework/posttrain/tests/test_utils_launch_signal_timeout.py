# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A container-startup timeout must reach the batch barrier before runtime activation."""

import os
import subprocess

import pytest

from cosmos_framework.posttrain.utils.launch_multinode import build_sbatch_script

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def script_for(value: str) -> str:
    return build_sbatch_script(
        run="python -m application",
        nodes=1,
        gpus_per_node=0,
        account="account",
        partition="cpu",
        time_limit="00:10:00",
        container_image="/image.sqsh",
        container_mounts="/lustre:/lustre",
        container_name="control",
        repo_root="/repo",
        ray_port=6379,
        log_path="/shared/main.log",
        env={"SIGNAL_PATH_TIMEOUT_SECONDS": value, "POSTTRAIN_TEST_RUNTIME_ONLY": "container-only"},
    )


@pytest.mark.parametrize("value", ["1", "600"])
def test_visibility_timeout_is_available_before_container_activation(value: str) -> None:
    script = script_for(value)
    preamble = script.split("# Preemption/timeout hook:", 1)[0]
    assert preamble.splitlines().count(f"export SIGNAL_PATH_TIMEOUT_SECONDS={value}") == 1
    result = subprocess.run(
        [
            "bash",
            "-c",
            preamble + '\nprintf "%s|%s" "$SIGNAL_PATH_TIMEOUT_SECONDS" "${POSTTRAIN_TEST_RUNTIME_ONLY-unset}"',
        ],
        env={"PATH": os.defpath},
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == value + "|unset"


@pytest.mark.parametrize("value", ["0", "-1", "cold", "600; echo unexpected"])
def test_invalid_bootstrap_timeout_is_rejected_before_submission(value: str) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        script_for(value)
