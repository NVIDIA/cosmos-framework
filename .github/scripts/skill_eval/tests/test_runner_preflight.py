# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Offline runner checks with no real Docker daemon, GPU, or network."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import runner_preflight as rp


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setattr(rp.os, "environ", {})
    monkeypatch.setattr(rp.shutil, "disk_usage", lambda path: SimpleNamespace(free=20 * 1024**3))
    monkeypatch.setattr(rp, "probe", lambda *args: pytest.fail("unexpected probe"))
    return tmp_path


def config(root, name=".agents/skills/demo", *, skill_md=True, **extra):
    path = root / name / "eval/eval.config"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"evals": [{"id": "cpu", "gpus": 0}, {"id": "gpu"}], **extra}))
    if skill_md:
        (path.parents[1] / "SKILL.md").touch()
    return path


@pytest.mark.parametrize(
    ("directory", "name", "skill"),
    [
        (".agents/skills", ".agents/skills/demo", "demo"),
        (".agents/skills", ".agents/skills/inference/demo", "demo"),
        (".agents/skills", ".agents/skills/optimizations/demo", "demo"),
        ("skills", "skills/demo", "demo"),
        ("skills", ".github/scripts/skill_eval/cosmos3-ci-smoke", "cosmos3-ci-smoke"),
    ],
)
def test_gpu_selection(runner, directory, name, skill):
    path = config(runner, name, gpus=4)
    assert rp.requested_gpus(runner, directory, skill, "cpu") == 0
    assert rp.requested_gpus(runner, directory, skill, "gpu") == 4
    path.write_text(json.dumps({"evals": [{"id": "gpu", "gpus": 2}, {"id": "cpu"}]}))
    assert rp.requested_gpus(runner, directory, skill, "gpu") == 2
    assert rp.requested_gpus(runner, directory, skill, "cpu") == 0


def test_standalone_and_group_rules(runner):
    import run_matrix as rm

    assert rp.SKILL_GROUPS == rm.SKILL_GROUPS
    standalone = runner / "runner_preflight.py"
    shutil.copy2(rp.__file__, standalone)
    assert subprocess.run([sys.executable, "-I", str(standalone), "--help"], capture_output=True).returncode == 0
    # Valid config without SKILL.md is rejected; unrelated README-only namesake does not block a valid skill.
    config(runner / "incomplete", ".agents/skills/inference/demo", skill_md=False, gpus=2)
    with pytest.raises(ValueError, match="SKILL.md"):
        rp.requested_gpus(runner / "incomplete", ".agents/skills", "demo", "gpu")
    config(runner / "readme_only", ".agents/skills/demo", gpus=2)
    (runner / "readme_only/.agents/skills/inference/demo").mkdir(parents=True)
    (runner / "readme_only/.agents/skills/inference/demo/README.md").write_text("notes\n")
    assert rp.requested_gpus(runner / "readme_only", ".agents/skills", "demo", "gpu") == 2
    for valid, other in (("demo", "inference/demo"), ("inference/demo", "demo")):
        root = runner / valid.replace("/", "_")
        config(root, f".agents/skills/{valid}", gpus=2)
        config(root, f".agents/skills/{other}", skill_md=False, gpus=4)
        with pytest.raises(ValueError, match="Ambiguous skill demo"):
            rp.requested_gpus(root, ".agents/skills", "demo", "gpu")
    config(runner, ".agents/skills/inference", gpus=1)
    with pytest.raises(ValueError, match="reserved skill group"):
        rp.requested_gpus(runner, ".agents/skills", "inference", "gpu")
    for group in rp.SKILL_GROUPS:
        for name in ("eval", *rp.SKILL_GROUPS):
            nested = runner / f"{group}_{name}"
            config(nested, f".agents/skills/{group}/{name}", gpus=1)
            with pytest.raises(ValueError, match="reserved skill group"):
                rp.requested_gpus(nested, ".agents/skills", name, "gpu")
    config(runner / "top_eval", ".agents/skills/eval", gpus=1)
    assert rp.requested_gpus(runner / "top_eval", ".agents/skills", "eval", "gpu") == 1
    for name in ("eval", "inference", "optimizations"):
        config(runner, f"skills/{name}", gpus=1)
        assert rp.requested_gpus(runner, "skills", name, "gpu") == 1


def test_reject_invalid_or_escaped_config(runner):
    path = config(runner, gpus=True)
    for case in ("gpu", "missing"):
        with pytest.raises(ValueError):
            rp.requested_gpus(runner, ".agents/skills", "demo", case)
    path.rename(runner / "other")
    path.symlink_to(runner / "other")
    with pytest.raises(ValueError):
        rp.requested_gpus(runner, ".agents/skills", "demo", "cpu")


def test_all_visible_gpus_checked(runner, monkeypatch):
    rp.check_capacity(runner, 0)
    monkeypatch.setattr(rp, "probe", lambda *_: "0, 0, 0\n1, 512, 0")
    rp.check_capacity(runner, 2)
    with pytest.raises(rp.Busy, match="Need 4"):
        rp.check_capacity(runner, 4)
    for busy in ("38000, 0", "0, 90"):
        monkeypatch.setattr(rp, "probe", lambda *_: f"0, {busy}\n1, 0, 0")
        with pytest.raises(rp.Busy, match="GPU 0 busy"):
            rp.check_capacity(runner, 1)


def test_runner_resources(runner, monkeypatch):
    monkeypatch.setenv("COSMOS_SKILL_EVAL_LEASE_END", "2020-01-01T00:00:00Z")
    with pytest.raises(ValueError, match="lease"):
        rp.check_capacity(runner, 0)
    monkeypatch.setenv("COSMOS_SKILL_EVAL_LEASE_END", "2099-01-01T00:00:00Z")
    monkeypatch.setenv("COSMOS_SKILL_EVAL_MIN_FREE_GIB", "30")
    with pytest.raises(rp.Busy, match="GiB"):
        rp.check_capacity(runner, 0)
    monkeypatch.setenv("COSMOS_SKILL_EVAL_MIN_FREE_GIB", "10")
    monkeypatch.setenv("COSMOS_SKILL_EVAL_IMAGE", "evaluator:ci")
    monkeypatch.setattr(rp, "probe", lambda *_: "other:ci\nregistry/example/evaluator:previous")
    with pytest.raises(rp.Busy, match="controller"):
        rp.check_capacity(runner, 0)
    monkeypatch.setenv("COSMOS_SKILL_EVAL_REQUIRED_PORTS", "8000")
    sock = MagicMock()
    sock.return_value.__enter__.return_value.bind.side_effect = OSError()
    monkeypatch.setattr(rp.socket, "socket", sock)
    with pytest.raises(rp.Busy, match="8000"):
        rp.check_capacity(runner, 0)


def test_socket_repair_stays_with_docker_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(rp.os, "environ", {"COSMOS_SKILL_EVAL_MIN_FREE_GIB": "0"})
    result = SimpleNamespace(returncode=1, stderr="permission denied connecting to /run/docker.sock")
    monkeypatch.setenv("COSMOS_SKILL_EVAL_IMAGE", "evaluator:ci")
    monkeypatch.setenv("NVIDIA_API_KEY", "fixture")

    def run(*args, **kwargs):
        assert "NVIDIA_API_KEY" not in kwargs["env"]
        return result

    monkeypatch.setattr(rp.subprocess, "run", run)
    rp.check_capacity(tmp_path, 0)
    result.stderr = "daemon unavailable"
    with pytest.raises(rp.Busy, match="docker"):
        rp.check_capacity(tmp_path, 0)


def test_lock_spans_exec_and_releases_on_exit(runner):
    config(runner)
    lock = runner / "shared.lock"
    env = {
        "COSMOS_SKILL_EVAL_LOCK_FILE": str(lock),
        "COSMOS_SKILL_EVAL_MIN_FREE_GIB": "0",
        "COSMOS_SKILL_EVAL_WAIT_SECONDS": "0",
        "COSMOS_EVAL_APP_HOST": "",
    }
    args = [sys.executable, rp.__file__, "--checkout", str(runner), "--skill", "demo", "--case", "cpu"]
    check_lock = """
import fcntl, sys
with open(sys.argv[1]) as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(17)
"""
    job = [*args, "--", sys.executable, "-c", check_lock, str(lock)]
    assert subprocess.run(job, env=env).returncode == 17
    subprocess.run(args, check=True, env=env)
    with lock.open() as held:
        rp.fcntl.flock(held, rp.fcntl.LOCK_EX)
        blocked = subprocess.run(job, env=env, capture_output=True, text=True)
        assert blocked.returncode == 1 and "Runner unavailable" in blocked.stderr


def test_credential_names_are_restricted_by_repository(runner):
    for root in (".agents/skills", "skills"):
        path = config(runner, f"{root}/demo", credentials=["HF_TOKEN", "GITHUB_TOKEN"])
        assert rp.requested_gpus(runner, root, "demo", "cpu") == 0
        for name in ("NGC_API_KEY", "INJECTED_TOKEN"):
            path.write_text(json.dumps({"evals": [{"id": "cpu", "credentials": [name]}]}))
            if root == "skills" and name == "NGC_API_KEY":
                assert rp.requested_gpus(runner, root, "demo", "cpu") == 0
            else:
                with pytest.raises(ValueError, match="credential"):
                    rp.requested_gpus(runner, root, "demo", "cpu")
