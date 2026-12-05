# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import download_checkpoints as checkpoints


def test_overlapping_cli_runs_publish_one_complete_workspace(tmp_path):
    """The second process must wait for the first transfer, then reuse it."""
    (tmp_path / "ngcsdk.py").write_text("""
from pathlib import Path
from types import SimpleNamespace
import os, time

class Client:
    def __init__(self):
        self.registry = SimpleNamespace(model=self)

    def download_version(self, model, destination):
        version = model.split(":")[1]
        control = Path(os.environ["TRANSFER_CONTROL"])
        # Exclusive creation detects even a second sequential download of a version.
        (control / (version + ".started")).touch(exist_ok=False)
        dest = Path(destination) / version
        dest.mkdir()
        (dest / "weights").write_text(version)
        for _ in range(500):
            if (control / "release").exists():
                break
            time.sleep(0.01)
        else:
            raise TimeoutError("transfer was never released")
        return SimpleNamespace(status="Completed", path=dest)
""")
    # Signal exactly when the other CLI process tries to acquire its first lock.
    (tmp_path / "sitecustomize.py").write_text("""
import fcntl, os
from pathlib import Path
original_flock = fcntl.flock
def observe_lock(fd, operation):
    if os.environ.get("WATCH_LOCK"):
        Path(os.environ["WATCH_LOCK"]).touch()
    return original_flock(fd, operation)
fcntl.flock = observe_lock
""")
    root = tmp_path / "models"
    cmd = [
        sys.executable, checkpoints.__file__, "--root", str(root),
        "--model-type", "reasoner", "--variant", "nano", "--precision", "bf16",
    ]
    env = dict(os.environ, PYTHONPATH=str(tmp_path), TRANSFER_CONTROL=str(tmp_path))
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True) as first:
        try:
            for _ in range(400):
                if list(tmp_path.glob("*.started")):
                    break
                assert first.poll() is None
                time.sleep(0.01)
            assert list(tmp_path.glob("*.started"))
            assert not list((root / "dl").glob("cosmos3_v*"))
            waiting = tmp_path / "waiting"
            observer_env = dict(env, WATCH_LOCK=str(waiting))
            with subprocess.Popen(cmd, env=observer_env, stdout=subprocess.PIPE, text=True) as second:
                for _ in range(400):
                    if waiting.exists():
                        break
                    assert second.poll() is None
                    time.sleep(0.01)
                assert waiting.exists()
                (tmp_path / "release").touch()
                path2 = second.communicate(timeout=10)[0].strip()
        finally:
            (tmp_path / "release").touch(exist_ok=True)
        path1 = first.communicate(timeout=10)[0].strip()
    assert first.returncode == second.returncode == 0
    assert path1 == path2 == "workspace/reasoner-nano-bf16"
    root.rename(tmp_path / "moved")
    moved = tmp_path / "moved"
    for artifact in checkpoints.checkpoint_artifacts("reasoner", "nano", "bf16"):
        weights = moved / path1 / artifact["workspace_path"] / "weights"
        assert weights.read_text() == artifact["ngc_version"]


def test_existing_workspace_is_reused_and_refreshed_in_place(tmp_path):
    # This is the on-disk layout made by the original downloader.
    source = tmp_path / "dl/cosmos3_vold"
    source.mkdir(parents=True)
    (source / "config").touch()
    workspace = tmp_path / "workspace/test"
    model = workspace / checkpoints.MODEL_WORKSPACE
    model.mkdir(parents=True)
    config = model / "config"
    config.symlink_to(os.path.relpath(source / "config", model))
    original = config.lstat().st_ino
    artifacts = [{"ngc_version": "old", "workspace_path": checkpoints.MODEL_WORKSPACE}]
    assert checkpoints.build_workspace(tmp_path, "test", artifacts) == workspace
    assert config.lstat().st_ino == original

    new = tmp_path / "dl/cosmos3_vnew"
    new.mkdir()
    (new / "weights").write_text("new")
    artifacts[0]["ngc_version"] = "new"
    assert checkpoints.build_workspace(tmp_path, "test", artifacts) == workspace
    assert not config.is_symlink()
    assert (model / "weights").read_text() == "new"


def test_failed_transfer_leaves_workspace_usable_and_retry_succeeds(tmp_path, monkeypatch):
    old = tmp_path / "dl/cosmos3_vold"
    old.mkdir(parents=True)
    (old / "weights").write_text("old")
    config = [{"ngc_version": "old", "workspace_path": checkpoints.MODEL_WORKSPACE}]
    workspace = checkpoints.build_workspace(tmp_path, "test", config)
    weights = workspace / checkpoints.MODEL_WORKSPACE / "weights"
    status = "Failed"

    def download_version(model, destination):
        artifact = Path(destination) / "new"
        artifact.mkdir()
        (artifact / "weights").write_text("new")
        return SimpleNamespace(status=status, path=artifact)

    registry = SimpleNamespace(model=SimpleNamespace(download_version=download_version))
    client = SimpleNamespace(registry=registry)
    monkeypatch.setitem(sys.modules, "ngcsdk", SimpleNamespace(Client=lambda: client))
    config[0]["ngc_version"] = "new"
    with pytest.raises(SystemExit, match="Failed"):
        checkpoints.build_workspace(tmp_path, "test", config)
    assert weights.read_text() == "old"
    assert not (tmp_path / "dl/cosmos3_vnew").exists()
    assert not list((tmp_path / "dl").glob(".partial-*"))
    status = "Completed"
    assert checkpoints.build_workspace(tmp_path, "test", config) == workspace
    assert weights.read_text() == "new"
