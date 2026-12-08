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

"""Independent configuration snapshots at component construction boundaries."""

from copy import deepcopy
from typing import TypeVar, cast

from omegaconf import DictConfig, ListConfig, OmegaConf, read_write
from omegaconf.base import Node

ConfigT = TypeVar("ConfigT")


def _clear_readonly(config: DictConfig | ListConfig) -> None:
    """Clear flags on actual child nodes without dereferencing interpolations."""
    OmegaConf.set_readonly(config, False)
    if config._is_interpolation() or config._is_none() or config._is_missing():
        return
    if isinstance(config, DictConfig):
        children = (config._get_node(key) for key in config.keys())
    else:
        children = (config._get_node(index) for index in range(len(config)))
    for child in children:
        if child is None:
            continue
        if not isinstance(child, Node):
            raise TypeError("Expected an OmegaConf node in the copied configuration")
        OmegaConf.set_readonly(child, False)
        if isinstance(child, (DictConfig, ListConfig)):
            _clear_readonly(child)


def copy_owned_config(config: ConfigT, *, writable: bool = False) -> ConfigT:
    """Copy nested values and resolve links before detaching an OmegaConf subtree.

    deepcopy alone retains OmegaConf's parent reference, so interpolations could
    otherwise continue reading another component's mutable configuration.
    Resolving configuration does not instantiate LazyCall model/codec targets.

    ``writable`` also clears explicit nested readonly flags for consumers that
    upgrade saved values. Resolve that snapshot in a private root context:
    OmegaConf's deepcopy otherwise retains its caller-owned parent, and a
    container interpolation can make resolve write into that parent.
    Config types and explicit struct policy are preserved; the default policy is unchanged.
    """
    if writable and isinstance(config, (DictConfig, ListConfig)):
        memo: dict[int, object] = {}
        private_root = cast(DictConfig | ListConfig, deepcopy(config._get_root(), memo))
        _clear_readonly(private_root)
        writable_config = cast(DictConfig | ListConfig, memo[id(config)])
        OmegaConf.resolve(writable_config)
        detached = OmegaConf.create(writable_config)
        _clear_readonly(detached)
        return cast(ConfigT, detached)
    owned = deepcopy(config)
    if isinstance(owned, (DictConfig, ListConfig)):
        with read_write(owned):
            OmegaConf.resolve(owned)
        owned = cast(ConfigT, OmegaConf.create(owned))
    return owned
