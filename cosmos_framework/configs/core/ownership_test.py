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

"""Configuration ownership must survive nested Hydra interpolations."""

from types import SimpleNamespace

import attrs
import pytest
from omegaconf import OmegaConf

from cosmos_framework.configs.core.ownership import copy_owned_config

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_snapshots_resolve_and_detach_cross_component_interpolations() -> None:
    root = OmegaConf.create(
        {
            "model": {"config": {"ema": {"rate": 0.1}, "shift": {"480": 3.5}}},
            "executor": {"config": {"ema": "${model.config.ema}", "shift": "${model.config.shift}"}},
        }
    )
    pipeline = copy_owned_config(root.model.config)
    executor = copy_owned_config(root.executor.config)
    root.model.config.ema.rate = 0.5
    root.model.config.shift["480"] = 8.0
    assert pipeline.ema.rate == executor.ema.rate == 0.1
    assert pipeline.shift["480"] == executor.shift["480"] == 3.5
    executor.ema.rate = 0.2
    executor.shift["480"] = 7.0
    assert pipeline.ema.rate == 0.1
    assert pipeline.shift["480"] == 3.5
    assert OmegaConf.to_container(executor, resolve=False) == {"ema": {"rate": 0.2}, "shift": {"480": 7.0}}


def test_snapshot_preserves_schema_and_does_not_instantiate_lazy_targets() -> None:
    @attrs.define
    class Settings:
        enabled: bool = False

    root = OmegaConf.create(
        {"settings": Settings(), "target": {"_target_": "must.not.be.imported.Factory"}},
        flags={"allow_objects": True},
    )
    owned = copy_owned_config(root)
    assert OmegaConf.get_type(owned.settings) is Settings
    assert owned.target._target_ == "must.not.be.imported.Factory"
    assert owned.settings is not root.settings


def test_plain_config_snapshot_copies_nested_mutable_values() -> None:
    original = SimpleNamespace(ema=SimpleNamespace(rate=0.1), groups=[1, 2])
    first = copy_owned_config(original)
    second = copy_owned_config(original)
    first.ema.rate = 0.2
    first.groups.append(3)
    assert original.ema.rate == second.ema.rate == 0.1
    assert original.groups == second.groups == [1, 2]


def test_readonly_config_keeps_its_policy_after_snapshot() -> None:
    original = OmegaConf.create({"source": 3, "component": {"value": "${source}"}})
    OmegaConf.set_readonly(original.component, True)
    owned = copy_owned_config(original.component)
    original.source = 7
    assert owned.value == 3
    assert OmegaConf.is_readonly(owned) is True


def test_writable_snapshot_clears_explicit_nested_flags_and_preserves_types() -> None:
    @attrs.define
    class Settings:
        enabled: bool = False

    original = OmegaConf.create({"settings": Settings(), "items": [{"rate": 0.1}]}, flags={"allow_objects": True})
    OmegaConf.set_struct(original.settings, True)
    nodes = (original, original.settings, original["items"], original["items"][0])
    for node in nodes:
        OmegaConf.set_readonly(node, True)
    owned = copy_owned_config(original, writable=True)
    assert OmegaConf.get_type(owned.settings) is Settings
    assert OmegaConf.is_struct(owned.settings) is True
    assert all(OmegaConf.is_readonly(node) is True for node in nodes)
    assert all(
        OmegaConf.is_readonly(node) is False for node in (owned, owned.settings, owned["items"], owned["items"][0])
    )
    owned.settings.enabled = True
    owned["items"][0].rate = 0.2
    owned["items"].append({"rate": 0.3})
    assert original.settings.enabled is False
    assert OmegaConf.to_container(original["items"], resolve=False) == [{"rate": 0.1}]


def test_writable_snapshot_resolves_container_links_only_in_its_private_parent_context() -> None:
    original = OmegaConf.create(
        {
            "value": 3,
            "source": {"nested": "${value}"},
            "component": {"mask": "${source}", "items": ["${source}"]},
            "unused": "${must.not.resolve}",
        }
    )
    OmegaConf.set_readonly(original.source, True)
    OmegaConf.set_readonly(original.component, True)
    OmegaConf.set_readonly(original.component["items"], True)
    before = OmegaConf.to_container(original, resolve=False)
    owned = copy_owned_config(original.component, writable=True)
    assert OmegaConf.to_container(owned, resolve=False) == {"mask": {"nested": 3}, "items": [{"nested": 3}]}
    assert OmegaConf.to_container(original, resolve=False) == before
    assert OmegaConf.is_readonly(original.source) is True
    assert OmegaConf.is_readonly(original.component) is True
    assert OmegaConf.is_readonly(original.component["items"]) is True
    owned.mask.nested = 7
    owned["items"][0].nested = 9
    assert OmegaConf.to_container(original, resolve=False) == before
