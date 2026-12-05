# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Executable contracts for the vLLM patch installers."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest

PATCH_ROOT = Path(__file__).resolve().parents[1] / "patches" / "vllm"


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(
        f"cosmos3_patch_{path.stem}_{uuid4().hex}",
        path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_patch_module(name: str, root: Path = PATCH_ROOT):
    return _load_module(root / name)


STRING_PATCH_CASES = (
    (
        "patch_mem_snapshot_retry.py",
        "utils/mem_utils.py",
        (
            "        self.free_memory, self.total_memory = "
            "torch.accelerator.get_memory_info(device)\n"
        ),
        "_cosmos3_attempt",
    ),
)


def _prepare_fake_vllm(tmp_path: Path, relative_path: str, text: str) -> Path:
    package = tmp_path / "vllm"
    package.mkdir(exist_ok=True)
    (package / "__init__.py").write_text('__version__ = "0.28.0"\n')
    target = package / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return target


def _run_patch(tmp_path: Path, script_name: str) -> subprocess.CompletedProcess[str]:
    environ = os.environ.copy()
    environ["PYTHONPATH"] = str(tmp_path)
    return subprocess.run(
        [sys.executable, str(PATCH_ROOT / script_name)],
        env=environ,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("script_name", "relative_path", "upstream", "marker"),
    STRING_PATCH_CASES,
)
def test_string_patch_installers_are_idempotent(
    tmp_path, script_name, relative_path, upstream, marker
):
    target = _prepare_fake_vllm(tmp_path, relative_path, upstream)

    first = _run_patch(tmp_path, script_name)
    assert first.returncode == 0, first.stderr
    installed = target.read_text()
    assert marker in installed

    second = _run_patch(tmp_path, script_name)
    assert second.returncode == 0, second.stderr
    assert target.read_text() == installed


@pytest.mark.parametrize(
    ("script_name", "relative_path", "_upstream", "_marker"),
    STRING_PATCH_CASES,
)
def test_string_patch_installers_fail_closed_on_unknown_upstream(
    tmp_path, script_name, relative_path, _upstream, _marker
):
    target = _prepare_fake_vllm(
        tmp_path,
        relative_path,
        "# incompatible future vLLM source\n",
    )

    result = _run_patch(tmp_path, script_name)

    assert result.returncode != 0
    assert "expected vLLM pattern" in result.stderr
    assert target.read_text() == "# incompatible future vLLM source\n"


def test_video_installer_preserves_upstream_and_is_idempotent(tmp_path):
    patch_video = _load_module(PATCH_ROOT / "patch_video.py")
    multimodal = tmp_path / "vllm" / "multimodal"
    multimodal.mkdir(parents=True)
    video_py = multimodal / "video.py"
    upstream = "VIDEO_LOADER_REGISTRY = object()\nclass Qwen3VLVideoBackend: pass\n"
    video_py.write_text(upstream)
    source = tmp_path / "pynvvc_backend.py"
    source.write_text("SIDE_CAR_VERSION = 1\n")

    patch_video.install_video_backend(multimodal, source)
    first = video_py.read_text()
    assert first.startswith(upstream)
    assert first.count(patch_video.MARKER) == 1

    source.write_text("SIDE_CAR_VERSION = 2\n")
    patch_video.install_video_backend(multimodal, source)
    assert video_py.read_text() == first
    assert (multimodal / "pynvvc_backend.py").read_text() == (
        "SIDE_CAR_VERSION = 2\n"
    )


def test_video_installer_fails_closed_on_unknown_upstream(tmp_path):
    patch_video = _load_module(PATCH_ROOT / "patch_video.py")
    multimodal = tmp_path / "vllm" / "multimodal"
    multimodal.mkdir(parents=True)
    (multimodal / "video.py").write_text("class UnknownVideoAPI: pass\n")
    source = tmp_path / "pynvvc_backend.py"
    source.write_text("SIDE_CAR = True\n")

    with pytest.raises(RuntimeError, match="VIDEO_LOADER_REGISTRY"):
        patch_video.install_video_backend(multimodal, source)
    assert not (multimodal / "pynvvc_backend.py").exists()


def test_logger_shim_is_idempotent_and_preserves_real_module(tmp_path):
    shims = _load_module(PATCH_ROOT / "patch_vllm_logger_shim.py")
    relocated = tmp_path / "entrypoints" / "serve" / "utils" / "request_logger.py"
    relocated.parent.mkdir(parents=True)
    relocated.write_text("class RequestLogger: pass\n")

    shims.install_shims(tmp_path)
    legacy = tmp_path / "entrypoints" / "logger.py"
    first = legacy.read_text()
    shims.install_shims(tmp_path)
    assert legacy.read_text() == first

    real_root = tmp_path / "real"
    real_legacy = real_root / "entrypoints" / "logger.py"
    real_legacy.parent.mkdir(parents=True)
    real_legacy.write_text("class RequestLogger: pass\n")
    shims.install_shims(real_root)
    assert real_legacy.read_text() == "class RequestLogger: pass\n"
