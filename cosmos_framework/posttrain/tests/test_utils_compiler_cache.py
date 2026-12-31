# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Node workspace admission and cleanup ownership."""

from pathlib import Path

import pytest

from cosmos_framework.posttrain.utils import compiler_cache

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_node_cache_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert compiler_cache._filesystem(tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.setattr(compiler_cache, "_PARENT", tmp_path)
    monkeypatch.setattr(compiler_cache, "_filesystem", lambda path: "ext4")
    sibling = tmp_path / "posttrain-43"
    sibling.mkdir()
    values = compiler_cache.enter()
    directory = tmp_path / "posttrain-42"
    assert Path(values["CUDA_CACHE_PATH"]).is_relative_to(directory)
    assert Path(values["TORCHINDUCTOR_CACHE_DIR"]).is_dir()
    assert Path(values["PYTORCH_KERNEL_CACHE_PATH"]).is_dir()
    assert Path(values["TORCH_EXTENSIONS_DIR"]).is_dir()
    assert {"TMPDIR", "RAY_TMPDIR", "HF_HOME", "FLASHINFER_CUBIN_DIR"}.isdisjoint(values)
    with pytest.raises(FileExistsError):
        compiler_cache.enter()
    monkeypatch.setenv("POSTTRAIN_NODE_CACHE_ROOT", str(directory))
    monkeypatch.setenv("POSTTRAIN_CACHE_OWNER", "another-run")
    with pytest.raises(RuntimeError, match="unowned"):
        compiler_cache.leave()
    assert directory.exists()
    monkeypatch.setenv("POSTTRAIN_CACHE_OWNER", values["POSTTRAIN_CACHE_OWNER"])
    compiler_cache.leave()
    assert sibling.is_dir() and not directory.exists()


def test_node_cache_refuses_wrong_mount_or_invalid_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "../other")
    monkeypatch.setattr(compiler_cache, "_PARENT", tmp_path)
    with pytest.raises(ValueError, match="SLURM_JOB_ID"):
        compiler_cache.enter()
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    for fs in ("tmpfs", "lustre"):
        monkeypatch.setattr(compiler_cache, "_filesystem", lambda path, fs=fs: fs)
        with pytest.raises(OSError, match=fs):
            compiler_cache.enter()
    assert not (tmp_path / "posttrain-42").exists()
