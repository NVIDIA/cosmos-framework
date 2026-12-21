# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Every algorithm root can opt out of experiment-catalog registration.

`build_root` imports the whole framework experiment catalog so posttrain experiments can inherit
framework experiments through `defaults`. That catalog reaches optional third-party dependencies the
posttrain runtime does not install; the framework's catalog walk skips only those modules. A concrete recipe that
fully populates its root needs no catalog at all, so every root builder must let it opt out.
"""

from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path

import pytest


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("module_name", ["config_dpo", "config_opd", "config_nft"])
def test_every_root_builder_can_disable_experiment_registration(module_name: str) -> None:
    """`config_grpo` already had this; a concrete recipe needs it on every algorithm root."""
    module = importlib.import_module(f"cosmos_framework.posttrain.config.{module_name}")
    parameter = inspect.signature(module.make_config).parameters.get("register_experiment_configs")
    assert parameter is not None, f"{module_name}.make_config must accept register_experiment_configs"
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is True


@pytest.mark.L0
@pytest.mark.CPU
def test_catalog_never_skips_missing_modules_under_its_own_package() -> None:
    from cosmos_framework.posttrain.config.config import _import_experiment_catalog, _missing_optional_dependency

    # Resolve the package of the installed implementation, even under test runners using a short module name.
    root = _import_experiment_catalog.__module__.partition(".")[0]
    assert _missing_optional_dependency(ModuleNotFoundError(name=f"{root}.not_here")) is None
    assert _missing_optional_dependency(ModuleNotFoundError(name="absent_library.submodule")) == "absent_library"
    assert _missing_optional_dependency(ModuleNotFoundError(name=None)) is None


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("failure", ["third_party", "first_party", "missing_name"])
def test_catalog_skips_only_absent_third_party_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Import an actual catalog. First-party errors and invalid symbol imports must propagate."""
    from cosmos_framework.posttrain.config.config import _import_experiment_catalog

    posttrain = _import_experiment_catalog.__module__.removesuffix(".config.config")
    package = tmp_path / f"posttrain_catalog_{failure}"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    for module in ("before", "later"):
        (package / f"{module}.py").write_text("REGISTERED = True\n", encoding="utf-8")
    faulty_import = {
        "third_party": "import absent_catalog_dependency.submodule",
        "first_party": f"import {posttrain}.no_such_catalog_module",
        "missing_name": f"from {posttrain} import no_such_catalog_symbol",
    }[failure]
    (package / "faulty.py").write_text(faulty_import + "\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        if failure == "third_party":
            skipped = _import_experiment_catalog(package.name)
            assert skipped == {f"{package.name}.faulty": "absent_catalog_dependency"}
            for module in ("before", "later"):
                assert sys.modules[f"{package.name}.{module}"].REGISTERED is True
        elif failure == "first_party":
            with pytest.raises(ModuleNotFoundError) as err:
                _import_experiment_catalog(package.name)
            assert err.value.name == f"{posttrain}.no_such_catalog_module"
        else:
            with pytest.raises(ImportError, match="no_such_catalog_symbol") as symbol_error:
                _import_experiment_catalog(package.name)
            assert not isinstance(symbol_error.value, ModuleNotFoundError)
    finally:
        for name in list(sys.modules):
            if name == package.name or name.startswith(package.name + "."):
                del sys.modules[name]
