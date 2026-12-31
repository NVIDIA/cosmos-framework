# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise the pre-Ray TransferQueue patch in a disposable installation."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cosmos_framework.posttrain.storage.patch import patch_transfer_queue

pytestmark = [pytest.mark.L1, pytest.mark.CPU]
UTILS = Path(__file__).resolve().parents[1] / "utils"


@pytest.fixture
def payload_workdir(tmp_path: Path) -> Path:
    # The public package and the monorepo place posttrain at different depths.
    namespace = patch_transfer_queue.__name__.partition(".")[0]
    package = next(parent for parent in UTILS.parents if parent.name == namespace)
    (tmp_path / namespace).symlink_to(package, target_is_directory=True)
    return tmp_path


def test_payload_layout(payload_workdir: Path) -> None:
    module = Path(*patch_transfer_queue.__name__.split(".")).with_suffix(".py")
    assert (payload_workdir / module).samefile(patch_transfer_queue.__file__)
    assert (UTILS / "run_container_payload.sh").is_file()


def test_tq_cache_patches_only_the_known_private_install_before_payload(payload_workdir: Path) -> None:
    tmp_path = payload_workdir
    spec = importlib.util.find_spec("transfer_queue")
    if spec is None or spec.origin is None:
        pytest.skip("Requires the agent runtime's TransferQueue dependency")
    original = (Path(spec.origin).parent / "utils/common.py").read_bytes()
    if hashlib.sha256(original).hexdigest() != patch_transfer_queue.ORIGINAL_SHA256:
        pytest.skip("Requires the unpatched TransferQueue revision")

    # Exercise the launcher against a disposable copy and simulate the Pyxis mount boundary.
    target = tmp_path / "transfer_queue/utils/common.py"
    target.parent.mkdir(parents=True)
    (target.parents[1] / "__init__.py").write_text('raise AssertionError("premature TQ import")\n')
    target.write_bytes(original)
    findmnt = tmp_path / "findmnt"
    findmnt.write_text('#!/bin/sh\necho "$TEST_MOUNT"\n')
    findmnt.chmod(0o755)
    command = ["bash", str(UTILS / "run_container_payload.sh"), str(tmp_path), "", "127.0.0.1", ""]
    env = {"PATH": f"{tmp_path}:{Path(sys.executable).parent}:{os.environ['PATH']}", "HOME": str(tmp_path)}
    for mount, enabled in (("/opt", 1), ("/", 0), ("/", 1), ("/", 1)):
        setup = f"export POSTTRAIN_TQ_CACHE_PHYSICAL_CORES={enabled} POSTTRAIN_NIXL_AUTO=0"
        result = subprocess.run(
            [*command, setup, "cat transfer_queue/utils/common.py"],
            env={**env, "posttrain_gpu_job": "42", "TEST_MOUNT": mount},
            capture_output=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        if mount == "/" and enabled:
            assert hashlib.sha256(target.read_bytes()).hexdigest() == patch_transfer_queue.PATCHED_SHA256
        else:
            assert target.read_bytes() == original
        assert result.stdout.endswith(target.read_bytes())

    unknown = original + b"\n# other version\n"
    target.write_bytes(unknown)
    patch_transfer_queue.apply_patch(target)
    assert target.read_bytes() == unknown
