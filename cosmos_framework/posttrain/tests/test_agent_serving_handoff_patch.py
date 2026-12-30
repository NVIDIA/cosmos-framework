# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise the patch CLI on isolated package sources, including incremental image builds."""

import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.runtime import patch_vllm

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
SERVING = ("vllm/serving.py", "vllm/v1/core/sched/scheduler.py")
WORKER = "vllm/v1/worker/gpu_worker.py"
OFFLOAD = "vllm/v1/kv_offload/cpu/gpu_worker.py"
ORIGINAL = "value = 1\n"
PATCHED = "value = 2\n"
CHAINED = "value = 3\n"


@pytest.fixture
def runtime(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    site = tmp_path / "site"
    for name in (*SERVING, WORKER, OFFLOAD):
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(ORIGINAL)
    (site / "vllm/__init__.py").touch()
    metadata = site / "vllm-0.30.0.dist-info/METADATA"
    metadata.parent.mkdir()
    metadata.write_text("Name: vllm\nVersion: 0.30.0\n")
    installer = tmp_path / "patch_vllm.py"
    shutil.copyfile(patch_vllm.__file__, installer)
    patch_specs = (
        ("vllm-0.30.0", [(SERVING[0], ORIGINAL, PATCHED), (SERVING[1], ORIGINAL, PATCHED)]),
        ("vllm-0.30.0-handoff", [(WORKER, ORIGINAL, PATCHED)]),
        ("vllm-0.30.0-routed-offload", [(SERVING[1], PATCHED, CHAINED), (OFFLOAD, ORIGINAL, PATCHED)]),
    )
    for stem, entries in patch_specs:
        manifest = {
            name: {
                "original_sha256": hashlib.sha256(before.encode()).hexdigest(),
                "patched_sha256": hashlib.sha256(after.encode()).hexdigest(),
            }
            for name, before, after in entries
        }
        (tmp_path / f"{stem}.json").write_text(json.dumps(manifest))
        diff = "".join(
            line
            for name, before, after in entries
            for line in difflib.unified_diff(
                before.splitlines(keepends=True), after.splitlines(keepends=True), f"a/{name}", f"b/{name}"
            )
        )
        (tmp_path / f"{stem}.diff").write_text(diff)
    return installer, dict(os.environ, PYTHONPATH=str(site))


def _run(runtime: tuple[Path, dict[str, str]], *args: str) -> subprocess.CompletedProcess[str]:
    installer, env = runtime
    return subprocess.run([sys.executable, str(installer), *args], env=env, capture_output=True, text=True, check=False)


def test_old_image_startup_leaves_worker_unchanged(runtime: tuple[Path, dict[str, str]]) -> None:
    site = Path(runtime[1]["PYTHONPATH"])
    for name in SERVING:
        (site / name).write_text(PATCHED)
    result = _run(runtime, "--check")
    assert result.returncode == 0, result.stderr
    assert "using pageable buffer backups" in result.stderr
    assert "lacks the routed-experts offload patch" in result.stderr
    assert (site / WORKER).read_text() == ORIGINAL
    assert (site / OFFLOAD).read_text() == ORIGINAL
    assert all((site / name).read_text() == PATCHED for name in SERVING)

    # Incremental migration upgrades an existing main-patched image without rebuilding from scratch.
    for args in ((), (), ("--check",)):
        migrated = _run(runtime, *args)
        assert migrated.returncode == 0, migrated.stderr
        assert (site / SERVING[0]).read_text() == PATCHED
        assert (site / SERVING[1]).read_text() == CHAINED
        assert (site / WORKER).read_text() == PATCHED
        assert (site / OFFLOAD).read_text() == PATCHED


@pytest.mark.parametrize("existing_serving_patch", [False, True])
def test_image_build_installs_both_patches_and_is_repeatable(
    runtime: tuple[Path, dict[str, str]], existing_serving_patch: bool
) -> None:
    site = Path(runtime[1]["PYTHONPATH"])
    if existing_serving_patch:
        for name in SERVING:
            (site / name).write_text(PATCHED)
    else:
        incompatible = _run(runtime, "--check")
        assert incompatible.returncode != 0
        assert all((site / name).read_text() == ORIGINAL for name in (*SERVING, WORKER, OFFLOAD))
    for args in ((), (), ("--check",)):
        result = _run(runtime, *args)
        assert result.returncode == 0, result.stderr
        assert "using pageable buffer backups" not in result.stderr
        assert "lacks the routed-experts offload patch" not in result.stderr
        assert (site / SERVING[0]).read_text() == PATCHED
        assert (site / SERVING[1]).read_text() == CHAINED
        assert (site / WORKER).read_text() == PATCHED
        assert (site / OFFLOAD).read_text() == PATCHED


@pytest.mark.parametrize("invalid_state", ["unknown_worker", "partial_serving", "partial_chained_offload"])
def test_startup_rejects_unknown_worker_and_partial_serving_patch(
    runtime: tuple[Path, dict[str, str]], invalid_state: str
) -> None:
    site = Path(runtime[1]["PYTHONPATH"])
    for name in SERVING:
        (site / name).write_text(PATCHED)
    if invalid_state == "unknown_worker":
        (site / WORKER).write_text("unrecognized source\n")
        expected = "Unrecognized vLLM source"
    elif invalid_state == "partial_serving":
        (site / SERVING[0]).write_text(ORIGINAL)
        expected = "Incomplete agent serving extension"
    else:
        (site / SERVING[1]).write_text(CHAINED)
        expected = "Incomplete agent serving extension"
    for args in (("--check",), ()):
        result = _run(runtime, *args)
        assert result.returncode != 0
        assert expected in result.stderr
