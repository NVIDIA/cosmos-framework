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

"""The legacy ``cosmos3`` and the new ``cosmos-framework`` distributions install side by side (RW-13 N).

The test builds both wheels from this checkout and installs them with ``--no-deps`` into one fresh virtual environment
outside the checkout, in both orders. In each order it checks that:

* both distributions import from the environment, and ``importlib.metadata`` reports both of them;
* no installed path is owned by both distributions, and the legacy distribution ships nothing below
  ``cosmos_framework``;
* uninstalling the distribution installed first leaves the other one importable, with its files intact.

It is an L1 test because the legacy wheel ships the repository's ``projects/`` and ``imaginaire/`` trees, which makes
the build and the installs take minutes. It needs ``hatchling`` in the running interpreter (the builds run without
build isolation, as ``package_test.py`` does) and pip 22.3 or newer (``pip --python``). Run it by hand with::

    pytest -m L1 cosmos_framework/configs/core/package_coexistence_test.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L1, pytest.mark.CPU]

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_REPOSITORY_ROOT = _PACKAGE_ROOT.parents[2]
_LEGACY_PROJECT = _REPOSITORY_ROOT / "packages/cosmos3"
_LEGACY = "cosmos3"
_NEW = "cosmos-framework"
_NEW_PACKAGE_PATH = "cosmos_framework/"

# Runs in the environment's interpreter: what each installed distribution provides.
_PROBE = r"""
import importlib, importlib.metadata as metadata, json, sys

report = {"sys_path": sys.path}
for name in sys.argv[1:]:
    try:
        distribution = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        report[name] = None
        continue
    report[name] = {
        "name": distribution.metadata["Name"],
        "version": distribution.version,
        "files": sorted(
            str(path) for path in distribution.files or () if ".dist-info/" not in str(path) and "__pycache__" not in str(path)
        ),
    }
modules = {}
for module in ("cosmos3", "cosmos_framework", "cosmos_framework.configs"):
    try:
        modules[module] = importlib.import_module(module).__file__
    except Exception as error:  # noqa: BLE001 - reported to the parent
        modules[module] = f"{type(error).__name__}: {error}"
report["modules"] = modules
print(json.dumps(report))
"""


def _clean_environment() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"}}


def _run(command: list[str], cwd: Path, *, clean: bool = True) -> str:
    environment = _clean_environment() if clean else dict(os.environ)
    completed = subprocess.run(command, cwd=cwd, env=environment, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, (command, completed.stdout[-3000:], completed.stderr[-3000:])
    return completed.stdout


@pytest.fixture(scope="module")
def wheels(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    output = tmp_path_factory.mktemp("wheels")
    built = {}
    for name, project in ((_LEGACY, _LEGACY_PROJECT), (_NEW, _PACKAGE_ROOT)):
        directory = output / name
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "-w",
                str(directory),
                str(project),
            ],
            output,
            clean=False,  # the builds run in this interpreter, with its hatchling
        )
        (built[name],) = directory.glob("*.whl")
    return built


def _environment(root: Path) -> Path:
    # Without pip: this interpreter's pip installs into it (``pip --python``), so no ensurepip is needed.
    _run([sys.executable, "-m", "venv", "--without-pip", str(root / "venv")], root)
    return root / "venv/bin/python"


def _pip(python: Path, root: Path, *arguments: str) -> None:
    _run([sys.executable, "-m", "pip", "--disable-pip-version-check", "--python", str(python), *arguments], root)


def _probe(python: Path, root: Path) -> dict:
    return json.loads(_run([str(python), "-I", "-c", _PROBE, _LEGACY, _NEW], root).strip().splitlines()[-1])


def _assert_both(report: dict, site: Path) -> None:
    legacy, new = report[_LEGACY], report[_NEW]
    assert legacy is not None and new is not None, report
    assert (legacy["name"], new["name"]) == (_LEGACY, _NEW)
    assert new["files"] and all(path.startswith(_NEW_PACKAGE_PATH) for path in new["files"]), new["files"][:5]
    assert not [path for path in legacy["files"] if path.startswith(_NEW_PACKAGE_PATH)]
    assert not set(legacy["files"]) & set(new["files"])
    modules = report["modules"]
    assert modules["cosmos3"] == str(site / "cosmos3/__init__.py"), modules
    assert modules["cosmos_framework"] == str(site / "cosmos_framework/__init__.py")
    assert modules["cosmos_framework.configs"] == str(
        site / "cosmos_framework/configs/__init__.py"
    )


@pytest.mark.parametrize("first", [_LEGACY, _NEW])
def test_legacy_and_new_distributions_install_and_uninstall_side_by_side(
    first: str, wheels: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> None:
    second = _NEW if first == _LEGACY else _LEGACY
    root = tmp_path_factory.mktemp(f"coexist-{first}-first")
    assert not root.resolve().is_relative_to(_REPOSITORY_ROOT)
    python = _environment(root)
    _pip(python, root, "install", "--no-deps", str(wheels[first]))
    _pip(python, root, "install", "--no-deps", str(wheels[second]))
    report = _probe(python, root)
    site = Path(_run([str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], root).strip())
    assert not [entry for entry in report["sys_path"] if Path(entry or ".").resolve().is_relative_to(_REPOSITORY_ROOT)]
    _assert_both(report, site)
    kept = report[second]["files"]

    _pip(python, root, "uninstall", "--yes", first)
    after = _probe(python, root)
    assert after[first] is None and after[second] is not None
    assert after[second]["files"] == kept
    assert all((site / path).exists() for path in kept)
    modules = after["modules"]
    if second == _NEW:
        assert modules["cosmos_framework"] == str(
            site / "cosmos_framework/__init__.py"
        )
        assert modules["cosmos_framework.configs"] == str(
            site / "cosmos_framework/configs/__init__.py"
        )
        assert modules["cosmos3"].startswith("ModuleNotFoundError"), modules
    else:
        assert modules["cosmos3"] == str(site / "cosmos3/__init__.py"), modules
        assert modules["cosmos_framework"].startswith("ModuleNotFoundError"), modules
