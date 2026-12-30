# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Docker exec and SquashFS activation must select the same runtime environment."""

import os
import re
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
DOCKER_DIR = Path(__file__).resolve().parents[1] / "docker"


@pytest.mark.parametrize(
    "flavor,group",
    [("cu130", "core"), ("cu130", "cosmos-rl-compat"), ("cu130", "agentic"), ("cu128", "legacy-cu128")],
)
def test_runtime_activation_matches_docker_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flavor: str, group: str
) -> None:
    from cosmos_framework.posttrain.utils.nixl_preflight import runtime_cuda_flavor

    dockerfile = (DOCKER_DIR / "Dockerfile.runtime").read_text().replace("\\\n", "")
    declarations = re.findall(r"^ENV (.+)$", dockerfile, re.MULTILINE)
    assert declarations
    keys = set(re.findall(r"\b([A-Z_][A-Z_0-9]*)=", " ".join(declarations)))
    # Neither side declares POSTTRAIN_CUDA_FLAVOR at top level: Docker derives it from the runtime group
    # (runtime_cuda_flavor), sourced activation from runtime.conf or the group.
    activation = tmp_path / "env.sh"
    activation.write_text((DOCKER_DIR / "runtime_env.sh").read_text())
    compat_dir = "/custom/cuda/compat/lib"
    (tmp_path / "runtime.conf").write_text(
        f"export POSTTRAIN_CUDA_FLAVOR={flavor}\nexport POSTTRAIN_CUDA_COMPAT_LIB_DIR={compat_dir}\n"
        f"export POSTTRAIN_RUNTIME_GROUP={group}\n"
    )
    base_env = {
        "PATH": os.defpath,
        "POSTTRAIN_RUNTIME_GROUP": group,
        "POSTTRAIN_CUDA_COMPAT_LIB_DIR": compat_dir,
    }

    def exported(script: str) -> dict[str, str]:
        output = subprocess.check_output(["bash", "-c", script + "\nenv -0", "bash", str(activation)], env=base_env)
        values = dict(entry.decode().split("=", 1) for entry in output.split(b"\0") if entry)
        with monkeypatch.context() as context:
            context.setattr(os, "environ", values)
            assert runtime_cuda_flavor() == flavor
            values["POSTTRAIN_CUDA_FLAVOR"] = runtime_cuda_flavor()
        return {key: values[key] for key in keys | {"POSTTRAIN_CUDA_FLAVOR"}}

    assert exported('source "$1"') == exported("\n".join(f"export {value}" for value in declarations))


_REJECTED_GROUP_HINTS = {
    "vllm030": "use cosmos-rl-compat",
    "cu130": "expected core, cosmos-rl-compat, agentic or legacy-cu128",
}


@pytest.mark.parametrize("group", _REJECTED_GROUP_HINTS)
def test_installer_rejects_removed_or_unknown_groups(group: str) -> None:
    result = subprocess.run(["bash", str(DOCKER_DIR / "install_runtime.sh"), group], text=True, capture_output=True)
    assert result.returncode == 2
    assert result.stderr.startswith(f"unsupported runtime group: {group};")
    assert _REJECTED_GROUP_HINTS[group] in result.stderr
