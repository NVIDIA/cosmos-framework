# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Independent configuration snapshots at component construction boundaries."""

from copy import deepcopy
from typing import Any, TypeVar, cast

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


def optional_config_value(config: Any, key: str, default: Any) -> Any:
    """Read a key that ``config``'s type may not declare, without raising inside OmegaConf.

    ``getattr(config, key, default)`` on an OmegaConf config whose type lacks ``key`` raises and catches an OmegaConf
    error, and that error's traceback keeps the calling frames (a training step's batch and encoded payload included)
    alive until the next cyclic garbage collection. ``OmegaConf.select`` returns the default without raising. Plain
    objects (attrs, dataclasses, test doubles) keep ``getattr``, which raises no OmegaConf error.
    """
    if OmegaConf.is_config(config):
        return OmegaConf.select(config, key, default=default)
    return getattr(config, key, default)
