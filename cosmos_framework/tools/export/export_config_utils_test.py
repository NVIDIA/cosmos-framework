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

import importlib
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import pytest

import cosmos_framework.configs.base
from cosmos_framework.tools.export.export_config_utils import (
    _discover_experiment_module,
    load_config_with_experiment_discovery,
    resolve_generator_kv_heads,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _write_registry(root: Path, relative: str, source: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    return path


@pytest.mark.parametrize("config_name", ["config", "production_config"])
def test_discovers_live_sim_auto_production_registry(config_name: str) -> None:
    root = (
        Path(__file__).resolve().parents[3]
    )  # G2a (declared): the repository root from the route home (six levels; legacy's scripts/ four)
    package = "cosmos_framework.configs.base.experiment.interactive"
    assert (
        _discover_experiment_module(
            f"{package}.{config_name}",
            str(root / package.replace(".", "/") / f"{config_name}.py"),
            "sim_auto_joint_stage3_sfdmd_all",
        )
        == f"{package}.production.auto.stage3_sfdmd"
    )


@pytest.mark.parametrize("directory", ["production", "experiment"])
@pytest.mark.parametrize("declaration", ['EXPERIMENT_NAME: str = "demo"', 'store(name="demo")', "demo: dict = {}"])
def test_discovery_ignores_tests_and_does_not_import_catalogs(tmp_path: Path, directory: str, declaration: str) -> None:
    _write_registry(tmp_path, f"{directory}/auto/stage3.py", declaration)
    for relative in ("auto/stage3_test.py", "auto/test_stage3.py", "tests/registry.py", "test/registry.py"):
        _write_registry(tmp_path, f"{directory}/{relative}", 'raise RuntimeError("demo")')
    _write_registry(tmp_path, f"{directory}/unrelated.py", 'raise RuntimeError("must never import")')
    assert _discover_experiment_module("configs.config", str(tmp_path / "config.py"), "demo") == (
        f"configs.{directory}.auto.stage3"
    )


def test_production_registration_takes_precedence_over_research(tmp_path: Path) -> None:
    for directory in ("production", "experiment"):
        _write_registry(tmp_path, f"{directory}/auto/stage3.py", 'EXPERIMENT_NAME = "demo"')
    assert _discover_experiment_module("configs.config", str(tmp_path / "config.py"), "demo") == (
        "configs.production.auto.stage3"
    )


@pytest.mark.parametrize("directory", ["production", "experiment"])
def test_ambiguous_registrations_preserve_full_discovery_fallback(tmp_path: Path, directory: str) -> None:
    for module in ("first", "second"):
        _write_registry(tmp_path, f"{directory}/{module}.py", 'EXPERIMENT_NAME = "demo"')
    assert _discover_experiment_module("configs.config", str(tmp_path / "config.py"), "demo") is None


def test_dynamic_and_unknown_selectors_preserve_full_discovery_fallback(tmp_path: Path) -> None:
    _write_registry(tmp_path, "experiment/stage3.py", 'EXPERIMENT_NAME = f"demo_{stage}"')
    assert _discover_experiment_module("configs.config", str(tmp_path / "config.py"), "demo_stage3") is None


@pytest.mark.parametrize("focused", [False, True])
def test_loader_selects_production_module_and_preserves_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, focused: bool
) -> None:
    package = tmp_path / "export_discovery_test_configs"
    _write_registry(package, "__init__.py", "")
    _write_registry(package, "production/__init__.py", "")
    _write_registry(package, "production/auto/__init__.py", "")
    registry = "export_discovery_test_configs.production.auto.stage3"
    _write_registry(package, "production/auto/stage3.py", 'EXPERIMENT_NAME = "demo"\nCONFIG = {"student": True}\n')
    # The real loader imports this factory and, for a declared selector, only its
    # selected registry. The unknown/dynamic case retains the legacy full load.
    _write_registry(
        package,
        "config.py",
        "import importlib\n"
        "def make_config(experiment_module=None):\n"
        "    if experiment_module is None:\n"
        "        return {'full_catalog': True}\n"
        "    return importlib.import_module(experiment_module).CONFIG\n",
    )
    _write_registry(package, "experiment/unrelated.py", 'raise RuntimeError("unrelated training dependency")')
    monkeypatch.syspath_prepend(str(tmp_path))
    helper = ModuleType("cosmos_framework.configs.base.config")
    monkeypatch.setattr(helper, "get_config_module", lambda _: "export_discovery_test_configs.config", raising=False)
    override = Mock(side_effect=lambda config, overrides: (config, overrides))
    monkeypatch.setattr(helper, "override", override, raising=False)
    monkeypatch.setitem(sys.modules, helper.__name__, helper)
    monkeypatch.setattr(cosmos_framework.configs.base, "config", helper, raising=False)
    experiment = "demo" if focused else "unknown_dynamic_recipe"
    try:
        result = load_config_with_experiment_discovery(
            str(package / "config.py"), experiment, overrides=["model.config.rolling_kv_cache_chunks=2"]
        )
        assert result == (
            {"student": True} if focused else {"full_catalog": True},
            ["--", f"experiment={experiment}", "model.config.rolling_kv_cache_chunks=2"],
        )
        assert (registry in sys.modules) is focused
        assert "export_discovery_test_configs.experiment.unrelated" not in sys.modules
    finally:
        for name in tuple(sys.modules):
            if name == "export_discovery_test_configs" or name.startswith("export_discovery_test_configs."):
                del sys.modules[name]
        importlib.invalidate_caches()


def test_loader_keeps_factories_without_focused_discovery(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    module = ModuleType("legacy_configs.config")
    monkeypatch.setattr(module, "__file__", str(tmp_path / "config.py"), raising=False)

    def make_config() -> dict[str, Any]:
        return {"legacy": True}

    monkeypatch.setattr(module, "make_config", make_config, raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    helper = ModuleType("cosmos_framework.configs.base.config")
    monkeypatch.setattr(helper, "get_config_module", lambda _: module.__name__, raising=False)
    monkeypatch.setattr(helper, "override", lambda config, overrides: config, raising=False)
    monkeypatch.setitem(sys.modules, helper.__name__, helper)
    monkeypatch.setattr(cosmos_framework.configs.base, "config", helper, raising=False)
    _write_registry(tmp_path, "production/stage3.py", 'EXPERIMENT_NAME = "demo"')
    assert load_config_with_experiment_discovery("legacy_configs/config.py", "demo") == {"legacy": True}


@pytest.mark.parametrize("is_moe", [False, True])
@pytest.mark.parametrize("gen_heads", [None, 2])
def test_generator_kv_heads_preserve_gqa_defaults(is_moe: bool, gen_heads: int | None) -> None:
    assert resolve_generator_kv_heads(2, gen_heads, is_moe=is_moe) == 2


def test_generator_specific_kv_heads_require_moe() -> None:
    assert resolve_generator_kv_heads(2, 4, is_moe=True) == 4
    with pytest.raises(ValueError, match="Generator-specific KV heads currently require"):
        resolve_generator_kv_heads(2, 4, is_moe=False)
