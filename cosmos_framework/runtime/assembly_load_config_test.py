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

import sys
from types import ModuleType, SimpleNamespace

import pytest

from cosmos_framework.configs import base as configs_base
from cosmos_framework.runtime import assembly


class _RecordingLock:
    active: bool
    events: list[str]
    exit_exception: BaseException | None

    def __init__(self, events: list[str]) -> None:
        self.active = False
        self.events = events
        self.exit_exception = None

    def __enter__(self) -> "_RecordingLock":
        assert not self.active
        self.active = True
        self.events.append("lock.enter")
        return self

    def __exit__(self, _exc_type: object, exc_value: object, _traceback: object) -> None:
        assert self.active
        self.active = False
        self.exit_exception = exc_value if isinstance(exc_value, BaseException) else None
        self.events.append("lock.exit")


def _install_config_helper(
    monkeypatch: pytest.MonkeyPatch,
    *,
    lock: object,
    get_config_module: object,
    override: object,
) -> None:
    config_helper = ModuleType("cosmos_framework.configs.base.config")
    config_helper._HYDRA_LOCK = lock
    config_helper.get_config_module = get_config_module
    config_helper.override = override
    monkeypatch.setitem(sys.modules, config_helper.__name__, config_helper)
    monkeypatch.setattr(configs_base, "config", config_helper, raising=False)


@pytest.mark.L0
@pytest.mark.CPU
def test_load_config_asserts_training_before_composition(monkeypatch: pytest.MonkeyPatch) -> None:
    import_attempted = False

    def import_module(_module_name: str) -> object:
        nonlocal import_attempted
        import_attempted = True
        raise AssertionError("configuration import must not run when TRAINING is false")

    monkeypatch.setattr(assembly, "TRAINING", False, raising=False)
    monkeypatch.setattr(assembly.importlib, "import_module", import_module, raising=False)

    with pytest.raises(AssertionError):
        assembly.load_config("config.py", "experiment")

    assert not import_attempted


@pytest.mark.L0
@pytest.mark.CPU
def test_load_config_composes_exact_overrides_under_the_hydra_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Override(str):
        pass

    events: list[str] = []
    lock = _RecordingLock(events)
    factory_config = object()
    composed_config = object()
    first_override = _Override("trainer.seed=17")
    second_override = _Override("model.hidden_size=32")
    received_overrides: list[str] | None = None

    def get_config_module(config_file: str) -> str:
        assert lock.active
        events.append(f"get_config_module:{config_file}")
        return "rf016g_test_config"

    def make_config() -> object:
        assert lock.active
        events.append("make_config")
        return factory_config

    def import_module(module_name: str) -> object:
        assert lock.active
        events.append(f"import_module:{module_name}")
        return SimpleNamespace(make_config=make_config)

    def override(config: object, overrides: list[str]) -> object:
        nonlocal received_overrides
        assert lock.active
        assert config is factory_config
        received_overrides = overrides
        events.append("override")
        return composed_config

    monkeypatch.setattr(assembly, "TRAINING", True, raising=False)
    _install_config_helper(
        monkeypatch,
        lock=lock,
        get_config_module=get_config_module,
        override=override,
    )
    monkeypatch.setattr(assembly.importlib, "import_module", import_module, raising=False)

    result = assembly.load_config(
        "recipe.py",
        "rf016g_experiment",
        overrides=[first_override, second_override],
    )

    assert result is composed_config
    assert events == [
        "lock.enter",
        "get_config_module:recipe.py",
        "import_module:rf016g_test_config",
        "make_config",
        "override",
        "lock.exit",
    ]
    assert received_overrides == [
        "--",
        "experiment=rf016g_experiment",
        "trainer.seed=17",
        "model.hidden_size=32",
    ]
    assert received_overrides is not None
    assert received_overrides[2] is first_override
    assert received_overrides[3] is second_override


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("failure_stage", ["get_config_module", "import_module", "make_config", "override"])
def test_load_config_preserves_exception_timing_and_releases_the_lock(
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    events: list[str] = []
    lock = _RecordingLock(events)
    failure = RuntimeError(f"{failure_stage} failed")
    factory_config = object()

    def stage(name: str, result: object) -> object:
        assert lock.active
        events.append(name)
        if name == failure_stage:
            raise failure
        return result

    def get_config_module(_config_file: str) -> str:
        return str(stage("get_config_module", "rf016g_test_config"))

    def import_module(_module_name: str) -> object:
        stage("import_module", None)
        return SimpleNamespace(make_config=make_config)

    def make_config() -> object:
        return stage("make_config", factory_config)

    def override(config: object, _overrides: list[str]) -> object:
        assert config is factory_config
        return stage("override", object())

    monkeypatch.setattr(assembly, "TRAINING", True, raising=False)
    _install_config_helper(
        monkeypatch,
        lock=lock,
        get_config_module=get_config_module,
        override=override,
    )
    monkeypatch.setattr(assembly.importlib, "import_module", import_module, raising=False)

    with pytest.raises(RuntimeError) as error:
        assembly.load_config("recipe.py", "rf016g_experiment", overrides=["trainer.seed=17"])

    expected_stages = ["get_config_module", "import_module", "make_config", "override"]
    assert error.value is failure
    assert events == ["lock.enter", *expected_stages[: expected_stages.index(failure_stage) + 1], "lock.exit"]
    assert lock.exit_exception is failure
    assert not lock.active
