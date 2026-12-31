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
SAMPLERS = ("vllm/v1/worker/gpu/sample/gumbel.py", "vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py")
OFFLOAD = "vllm/v1/kv_offload/cpu/gpu_worker.py"
ORIGINAL = "value = 1\n"
PATCHED = "value = 2\n"
CHAINED = "value = 3\n"
SNAPSHOT = "value = 4\n"


@pytest.fixture
def runtime(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    site = tmp_path / "site"
    for name in (*SERVING, WORKER, OFFLOAD, *SAMPLERS):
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
        ("vllm-0.30.0-block-verification", [(name, ORIGINAL, PATCHED) for name in SAMPLERS]),
        ("vllm-0.30.0-handoff", [(WORKER, ORIGINAL, PATCHED)]),
        ("vllm-0.30.0-routed-offload", [(SERVING[1], PATCHED, CHAINED), (OFFLOAD, ORIGINAL, PATCHED)]),
        ("vllm-0.30.0-r3-snapshot", [(SERVING[1], CHAINED, SNAPSHOT), (OFFLOAD, PATCHED, SNAPSHOT)]),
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

    assert _run(runtime, "--check", "--require-r3-snapshot").returncode != 0

    # Incremental migration upgrades an existing main-patched image without rebuilding from scratch.
    for args in ((), (), ("--check", "--require-r3-snapshot")):
        migrated = _run(runtime, *args)
        assert migrated.returncode == 0, migrated.stderr
        assert (site / SERVING[0]).read_text() == PATCHED
        assert (site / SERVING[1]).read_text() == SNAPSHOT
        assert (site / WORKER).read_text() == PATCHED
        assert (site / OFFLOAD).read_text() == SNAPSHOT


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
    for args in ((), (), ("--check", "--require-r3-snapshot")):
        result = _run(runtime, *args)
        assert result.returncode == 0, result.stderr
        assert "using pageable buffer backups" not in result.stderr
        assert "lacks the routed-experts offload patch" not in result.stderr
        assert (site / SERVING[0]).read_text() == PATCHED
        assert (site / SERVING[1]).read_text() == SNAPSHOT
        assert (site / WORKER).read_text() == PATCHED
        assert (site / OFFLOAD).read_text() == SNAPSHOT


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


def test_snapshot_patch_requires_a_complete_upgrade(runtime: tuple[Path, dict[str, str]]) -> None:
    site = Path(runtime[1]["PYTHONPATH"])
    for name, value in ((SERVING[0], PATCHED), (SERVING[1], CHAINED), (WORKER, PATCHED), (OFFLOAD, PATCHED)):
        (site / name).write_text(value)
    compatible = _run(runtime, "--check")
    assert compatible.returncode == 0, compatible.stderr
    missing = _run(runtime, "--check", "--require-r3-snapshot")
    assert missing.returncode != 0 and "require vllm-0.30.0-r3-snapshot" in missing.stderr
    assert (site / SERVING[1]).read_text() == CHAINED and (site / OFFLOAD).read_text() == PATCHED

    migrated = _run(runtime)
    assert migrated.returncode == 0, migrated.stderr
    assert _run(runtime, "--check", "--require-r3-snapshot").returncode == 0
    (site / SERVING[1]).write_text(CHAINED)
    for args in (("--check",), ()):
        incomplete = _run(runtime, *args)
        assert incomplete.returncode != 0 and "Incomplete agent serving extension" in incomplete.stderr


def test_snapshot_capability_only_reports_a_fully_verified_layer(
    runtime: tuple[Path, dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    installer, env = runtime
    site = Path(env["PYTHONPATH"])
    monkeypatch.setattr(patch_vllm, "__file__", str(installer))
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, "vllm", raising=False)
    for name in SERVING:
        (site / name).write_text(PATCHED)
    for scheduler, offload in ((PATCHED, ORIGINAL), (CHAINED, PATCHED), (SNAPSHOT, SNAPSHOT)):
        (site / SERVING[1]).write_text(scheduler)
        (site / OFFLOAD).write_text(offload)
        capable = scheduler == SNAPSHOT
        assert patch_vllm.apply_patch(check=True) is capable
        if capable:
            assert patch_vllm.apply_patch(check=True, require_r3_snapshot=True) is True
        else:
            with pytest.raises(RuntimeError, match="R3 optimizations require"):
                patch_vllm.apply_patch(check=True, require_r3_snapshot=True)
        assert (site / SERVING[1]).read_text() == scheduler
        assert (site / OFFLOAD).read_text() == offload

    (site / OFFLOAD).write_text(PATCHED)
    with pytest.raises(RuntimeError, match="Incomplete agent serving extension"):
        patch_vllm.apply_patch(check=True)


def test_block_verification_is_checked_before_standalone_and_inprocess_launch(
    runtime: tuple[Path, dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.posttrain.config.build import build_ppo_vllm_rollout, build_vllm_rollout
    from cosmos_framework.posttrain.config.rl import RolloutConfig
    from cosmos_framework.posttrain.roles.rollout.serving import server
    from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

    installer, env = runtime
    site = Path(env["PYTHONPATH"])
    monkeypatch.setattr(patch_vllm, "__file__", str(installer))
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, "vllm", raising=False)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    spec = {"method": "dspark", "rejection-sample-method": "block"}
    cfg = RolloutConfig(speculative_config=spec)
    with pytest.raises(RuntimeError, match="requires vllm-0.30.0-block-verification"):
        build_vllm_rollout(cfg, packer=None)
    with pytest.raises(RuntimeError, match="requires vllm-0.30.0-block-verification"):
        build_ppo_vllm_rollout(cfg, packer=None, behavior_top_k=1)

    # A standalone server also needs the base extension. It must refuse before exec.
    for name in SERVING:
        (site / name).write_text(PATCHED)
    with agent_run_dir() as root:
        monkeypatch.setenv("AGENT_MEDIA_ROOT", str(root))
        monkeypatch.setenv("AGENT_WORKER_ID", "test")
        monkeypatch.setattr(sys, "argv", ["server", "model", "-sc", json.dumps(spec)])
        monkeypatch.setattr(os, "execv", lambda *_: pytest.fail("unexpected launch"))
        with pytest.raises(RuntimeError, match="requires vllm-0.30.0-block-verification"):
            server.main()


def test_block_verification_upgrade_is_complete_and_read_only_on_check(runtime: tuple[Path, dict[str, str]]) -> None:
    site = Path(runtime[1]["PYTHONPATH"])
    for name in SERVING:
        (site / name).write_text(PATCHED)
    strict = ("--check", "--require-block-verification")
    older = _run(runtime, "--check")
    assert older.returncode == 0 and "lacks the block verification fix" in older.stderr
    missing = _run(runtime, *strict)
    assert missing.returncode != 0 and "requires vllm-0.30.0-block-verification" in missing.stderr
    assert all((site / name).read_text() == ORIGINAL for name in SAMPLERS)
    installed = _run(runtime)
    assert installed.returncode == 0, installed.stderr
    assert _run(runtime, *strict).returncode == 0
    (site / SAMPLERS[0]).write_text(ORIGINAL)
    for args in (("--check",), ()):
        partial = _run(runtime, *args)
        assert partial.returncode != 0 and "Incomplete agent serving extension" in partial.stderr
