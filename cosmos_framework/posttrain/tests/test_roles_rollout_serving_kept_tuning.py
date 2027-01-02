# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A kept tuning result is copied into an engine of one GPU, the first one stays, and a bad folder never stops an engine."""

from __future__ import annotations

import multiprocessing
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.posttrain.roles.rollout.serving import kept_tuning

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Config:
    def __init__(self, model: str, revision: str, layers: int = 2) -> None:
        def hf() -> Any:
            return types.SimpleNamespace(_name_or_path=model, layers=layers)

        self.model_config = types.SimpleNamespace(
            model=model,
            model_weights=model,
            revision=revision,
            code_revision=revision,
            hf_config=hf(),
            hf_text_config=hf(),
        )

    def compute_hash(self) -> str:
        return repr(self.model_config)


@pytest.fixture
def vllm(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """The three vLLM modules the wrapper reads; an engine's own file is ``runner.own``."""
    state = types.SimpleNamespace(world_size=1, tuned=0)
    names = ("vllm", "vllm.distributed", "vllm.distributed.parallel_state", "vllm.model_executor")
    names += ("vllm.model_executor.warmup", "vllm.model_executor.warmup.flashinfer_autotune_cache")
    names += ("vllm.model_executor.warmup.kernel_warmup",)
    modules = {name: types.ModuleType(name) for name in names}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            setattr(modules[name.rpartition(".")[0]], name.rpartition(".")[2], module)
    modules["vllm.distributed.parallel_state"].get_world_group = lambda: state
    modules["vllm.model_executor.warmup.flashinfer_autotune_cache"].resolve_flashinfer_autotune_file = lambda r: r.own

    def flashinfer_autotune(runner: Any) -> None:
        """Like vLLM: starts from the engine's file and measures only what is missing."""
        if not runner.own.exists():
            state.tuned += 1
            runner.own.write_text(f"result {state.tuned}")

    state.kernel_warmup = modules["vllm.model_executor.warmup.kernel_warmup"]
    state.kernel_warmup.flashinfer_autotune = flashinfer_autotune
    monkeypatch.setattr(kept_tuning.importlib.metadata, "version", lambda package: kept_tuning.VLLM_VERSION)
    gpu = types.SimpleNamespace(get_device_name=lambda: "GB300")
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=gpu))
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    return state


def _runner(tmp_path: Path, name: str, **config: Any) -> Any:
    (tmp_path / name).mkdir()
    return types.SimpleNamespace(
        own=tmp_path / name / "autotune_configs.json", vllm_config=_Config(f"/checkpoints/{name}", name, **config)
    )


def test_the_next_run_starts_from_the_first_result(vllm: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "kept"
    monkeypatch.setenv(kept_tuning.ENVIRONMENT, str(folder))
    kept_tuning.install()
    kept_tuning.install()
    first, second, other = _runner(tmp_path, "a"), _runner(tmp_path, "b"), _runner(tmp_path, "c", layers=3)
    vllm.kernel_warmup.flashinfer_autotune(first)
    (kept,) = folder.glob("*/autotune_configs.json")
    assert (kept.read_text(), kept.stat().st_mode & 0o777) == ("result 1", 0o644)
    vllm.kernel_warmup.flashinfer_autotune(second)
    assert (second.own.read_text(), vllm.tuned) == ("result 1", 1)
    assert second.vllm_config.model_config.model == "/checkpoints/b"
    assert second.vllm_config.model_config.hf_config._name_or_path == "/checkpoints/b"
    vllm.kernel_warmup.flashinfer_autotune(other)
    assert (other.own.read_text(), len(list(folder.iterdir()))) == ("result 2", 2)
    assert len(list(kept.parent.iterdir())) == 1


def test_the_first_of_several_engines_wins(tmp_path: Path) -> None:
    results = [tmp_path / name for name in ("a", "b")]
    for result in results:
        result.write_text(result.name)
        kept_tuning.keep(result, tmp_path / "kept/key/file")
    assert [path.read_text() for path in (tmp_path / "kept/key").iterdir()] == ["a"]


def test_an_engine_of_several_gpus_tunes_at_every_start(
    vllm: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(kept_tuning.ENVIRONMENT, str(tmp_path / "kept"))
    vllm.world_size = 4
    kept_tuning.install()
    for name in ("a", "b"):
        vllm.kernel_warmup.flashinfer_autotune(_runner(tmp_path, name))
    assert vllm.tuned == 2 and not (tmp_path / "kept").exists()


def test_a_folder_that_cannot_be_used_does_not_stop_the_engine(
    vllm: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "file").write_text("")
    monkeypatch.setenv(kept_tuning.ENVIRONMENT, str(tmp_path / "file"))
    kept_tuning.install()
    vllm.kernel_warmup.flashinfer_autotune(_runner(tmp_path, "a"))
    assert vllm.tuned == 1


@pytest.mark.parametrize("off", ["variable", "api server", "version"])
def test_vllm_stays_untouched(vllm: Any, monkeypatch: pytest.MonkeyPatch, off: str) -> None:
    monkeypatch.setenv(kept_tuning.ENVIRONMENT, "" if off == "variable" else "/kept")
    if off == "api server":
        monkeypatch.setattr(multiprocessing, "parent_process", lambda: None)
    if off == "version":
        monkeypatch.setattr(kept_tuning.importlib.metadata, "version", lambda package: "0.31.0")
    before = vllm.kernel_warmup.flashinfer_autotune
    kept_tuning.install()
    assert vllm.kernel_warmup.flashinfer_autotune is before


@pytest.mark.parametrize("link", [False, True])
def test_a_folder_that_exists_keeps_its_permissions(tmp_path: Path, link: bool) -> None:
    (tmp_path / "result").write_text("tuned")
    folder = target = tmp_path / "existing"
    target.mkdir(mode=0o700)
    if link:
        folder = tmp_path / "link"
        folder.symlink_to(target)
    kept_tuning.keep(tmp_path / "result", folder / "file")
    assert ((folder / "file").read_text(), target.stat().st_mode & 0o777) == ("tuned", 0o700)


def test_a_new_folder_is_opened_whatever_the_umask(tmp_path: Path) -> None:
    (tmp_path / "result").write_text("tuned")
    umask = os.umask(0o077)
    try:
        kept_tuning.keep(tmp_path / "result", tmp_path / "new/file")
    finally:
        os.umask(umask)
    assert (tmp_path / "new").stat().st_mode & 0o777 == 0o755


def test_what_replaces_the_new_folder_is_left_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "result").write_text("tuned")
    other = tmp_path / "other"
    other.mkdir(mode=0o700)
    # Another process puts a link in the place of the folder between its creation and the change of its permissions.
    monkeypatch.setattr(Path, "mkdir", lambda self, **options: self.symlink_to(other))
    with pytest.raises(OSError):
        kept_tuning.keep(tmp_path / "result", tmp_path / "new/file")
    assert (other.stat().st_mode & 0o777, list(other.iterdir())) == (0o700, [])
