# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import importlib.util
from pathlib import Path

import pytest


_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "docker"
    / "verify_python_cve_contracts.py"
)
_SPEC = importlib.util.spec_from_file_location("verify_python_cve_contracts", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


class _Dist:
    def __init__(self, name, version, location):
        self.metadata = {"Name": name}
        self.version = version
        self._location = location

    def locate_file(self, path):
        return f"{self._location}/{path}"


def _fixed_dists(location="/venv"):
    return [
        _Dist(package_name, str(minimum), location)
        for package_name, minimum in _MODULE.FIXED_MINIMUMS.items()
    ]


def test_fixed_minimum_versions_pass(monkeypatch):
    monkeypatch.setattr(_MODULE.metadata, "distributions", _fixed_dists)

    _MODULE.verify_versions()


def test_shadowed_system_copy_below_minimum_fails(monkeypatch):
    dists = _fixed_dists() + [_Dist("certifi", "2026.7.22", "/system")]
    monkeypatch.setattr(_MODULE.metadata, "distributions", lambda: dists)

    with pytest.raises(
        RuntimeError,
        match=r"certifi 2026\.7\.22 at /system/ is below fixed version 2026\.10\.18",
    ):
        _MODULE.verify_versions()


def test_missing_pinned_package_fails(monkeypatch):
    dists = [d for d in _fixed_dists() if d.metadata["Name"] != "nltk"]
    monkeypatch.setattr(_MODULE.metadata, "distributions", lambda: dists)

    with pytest.raises(RuntimeError, match="Missing CVE-pinned packages: \\['nltk'\\]"):
        _MODULE.verify_versions()
