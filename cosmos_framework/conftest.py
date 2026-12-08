# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Honor the documented repository-root CWD of one source-preserved test.

Also keep multiprocessing's AF_UNIX listener paths bindable under a long ``TMPDIR``.
"""

import hashlib
import os
import stat
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.testing.import_boundary import (  # noqa: F401  -- shared fixture
    frozen_roots_forbidden,
)

# The process-wide compiler settings the autouse fixture below restores, bound ONCE at conftest import time: a test may
# stub the import machinery (``importlib.import_module``, ``sys.modules``) for its own duration, and the fixture must not
# import -- nor resolve a torch config *alias*, which torch implements through ``importlib.import_module`` -- while such a
# stub is active (RF-033-1 fix-up: ``cosmos_framework/runtime/assembly_load_config_test.py``'s stub was hit at teardown).
try:
    import torch._dynamo.config as _dynamo_config
    import torch.fx.experimental._config as _fx_config
except ImportError:  # a torch-less environment: the fixture yields and returns
    _dynamo_config = _fx_config = None  # type: ignore[assignment]

# Python 3.12 multiprocessing binds resource-sharer sockets (torch's file-descriptor tensor
# transfer from DataLoader workers) at <tmp>/pymp-XXXXXXXX/listener-XXXXXXXX. sun_path holds at
# most 107 bytes, so a deep TMPDIR (such as a CI TMPDIR deep inside the clone, 76 bytes in an earlier CI layout)
# makes that bind fail in the worker's queue feeder thread and the parent waits forever.
_AF_UNIX_PATH_MAX = 107
_MULTIPROCESSING_LISTENER_SUFFIX = len("/pymp-XXXXXXXX/listener-XXXXXXXX")


def _short_temp_dir(base: str, root: str = "/tmp") -> str:
    """Return a private short real directory under ``root`` to use as TMPDIR instead of ``base``.

    It is a real directory, not a symlink, so ``realpath`` of temp paths stays equal to the paths
    themselves (git worktrees, path comparisons). ``os.mkdir`` is atomic for concurrent xdist
    workers. An existing object is trusted only if ``lstat`` shows a directory (not a symlink) owned
    by this user with no group/other access. Anything else, or an unwritable ``root``, is an error:
    there is no silent fallback to another directory.
    """
    digest = hashlib.sha256(os.fsencode(os.path.realpath(base))).hexdigest()[:16]
    path = os.path.join(root, f"cosmos3-shadow-tmp-{os.getuid()}-{digest}")
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    except OSError as error:
        raise RuntimeError(f"cannot create the short TMPDIR {path}: {error}") from error
    status = os.lstat(path)
    if not stat.S_ISDIR(status.st_mode):
        raise RuntimeError(f"short TMPDIR {path} exists and is not a real directory")
    if status.st_uid != os.getuid():
        raise RuntimeError(f"short TMPDIR {path} is owned by uid {status.st_uid}, not {os.getuid()}")
    if status.st_mode & 0o077:
        raise RuntimeError(f"short TMPDIR {path} is accessible to group/other (mode {status.st_mode & 0o777:o})")
    return path


def _bindable_temp_dir() -> None:
    """Point TMPDIR at a private short directory when its socket paths would not fit."""
    base = tempfile.gettempdir()
    if (
        not sys.platform.startswith("linux")
        or len(os.fsencode(base)) + _MULTIPROCESSING_LISTENER_SUFFIX <= _AF_UNIX_PATH_MAX
    ):
        return
    short = _short_temp_dir(base)
    for name in ("TMPDIR", "TEMP", "TMP"):
        os.environ[name] = short
    tempfile.tempdir = None  # Re-read the environment; spawned and forked workers inherit it.


_bindable_temp_dir()

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
# RW-13 N: this conftest moved with the package from the former refactor workspace; its hooks also apply to the
# parity tools under migration/, which sit inside the package directory.
_PACKAGE_ROOT = Path(__file__).resolve().parent
_QWEN3_TEST = _PACKAGE_ROOT / "model/reasoner/llm/qwen3/qwen3_test.py"
# RF-024T P3 U2 (decision D-U2-12): the UniAE submitter keeps its repository-relative command strings (D-U2-6), and its
# secrets original sources the worker setup they name, so the original runs from the repository root like its source.
_UNIAE_SUBMIT_SECRETS_TEST = _PACKAGE_ROOT / "scripts/training/tokenizer/visual/submit_gb200_secrets_test.py"


class _RepositoryRootModule(pytest.Module):
    """Import the Qwen3 source test from its documented working directory."""

    def _getobj(self) -> Any:
        working_directory = Path.cwd()
        try:
            os.chdir(_REPOSITORY_ROOT)
            return super()._getobj()
        finally:
            os.chdir(working_directory)


def pytest_pycollect_makemodule(module_path: Path, parent: pytest.Collector) -> pytest.Module | None:
    """Use the scoped collector only for the source-preserved Qwen3 test."""
    if module_path.resolve() == _QWEN3_TEST:
        return _RepositoryRootModule.from_parent(parent, path=module_path)
    return None


def pytest_configure(config: pytest.Config) -> None:
    """Register Hydra's core plugin configs (``hydra/sweeper``, ``hydra/launcher``) before any test runs.

    Hydra registers them in the process-wide ``ConfigStore`` only on its first plugin discovery. A test that deep-copies
    ``ConfigStore.repo``, composes (the first discovery registers them into the live repo) and restores its snapshot
    removes them for the rest of the process, while the plugin singleton never registers them again; every later
    compose then fails with "Could not find 'hydra/sweeper/basic'" whatever the xdist layout (RW13FF-VTC-30: the
    dataset copies' local_simulation/config_test.py, which snapshots and composes in two of its tests). Discovering the
    plugins once at start-up puts them in every snapshot. Test infrastructure only: no test is adapted.
    """
    try:
        from hydra.core.plugins import Plugins
    except ImportError:
        return
    Plugins.instance()


@pytest.fixture(autouse=True)
def _restore_process_wide_compiler_settings() -> Iterator[None]:
    """Snapshot and restore the process-wide Dynamo / symbolic-shape settings around every test (RF-033-1 REVIEW M5).

    ``inference/loading/compile.py::apply_original_compiler_settings`` sets ``torch._dynamo.config.recompile_limit`` /
    ``accumulated_cache_size_limit`` and ``torch.fx.experimental._config.use_duck_shape`` on every network load, as the
    original's ``before_load_model`` did; a pre-existing loader test that loads a network would otherwise leave those
    values in the xdist worker for the tests that follow. Test infrastructure only: no test is adapted. Without torch the
    fixture is a no-op. The config modules are bound at conftest import time and addressed by their canonical names, so
    the fixture never imports or resolves an alias while a test's importer stub is active (see the module-level import).
    """
    if _dynamo_config is None or _fx_config is None:
        yield
        return
    # The canonical names only: ``cache_size_limit`` / ``accumulated_cache_size_limit`` are aliases on torch >= 2.7, and
    # torch resolves an alias through ``importlib.import_module`` on every read and write -- which a test's importer stub
    # would intercept. ``accumulated_recompile_limit`` is canonical from 2.7 on; before it the old name is the canonical one.
    accumulated = (
        "accumulated_recompile_limit"
        if getattr(_dynamo_config, "accumulated_recompile_limit", None) is not None
        else "accumulated_cache_size_limit"
    )
    names = ("recompile_limit", accumulated)
    before = {name: getattr(_dynamo_config, name) for name in names}
    duck_shape = _fx_config.use_duck_shape
    try:
        yield
    finally:
        for name, value in before.items():
            setattr(_dynamo_config, name, value)
        _fx_config.use_duck_shape = duck_shape


@pytest.fixture(autouse=True)
def _qwen3_repository_root_cwd(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run Qwen3 cases from the same repository root required by their source."""
    if Path(str(request.path)).resolve() == _QWEN3_TEST:
        monkeypatch.chdir(_REPOSITORY_ROOT)
    yield


@pytest.fixture(autouse=True)
def _uniae_submit_secrets_repository_root_cwd(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Run the UniAE submitter's secrets cases from the repository root their command strings are relative to."""
    if Path(str(request.path)).resolve() == _UNIAE_SUBMIT_SECRETS_TEST:
        monkeypatch.chdir(_REPOSITORY_ROOT)
    yield
