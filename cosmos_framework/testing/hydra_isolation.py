# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Test-only Hydra registry isolation for the framework's config tests.

``isolated_hydra_config_store`` is the canonical helper of ``ci_cd/hydra_test_utils.py``, carried here so that tests
shipped with the framework do not import from ``ci_cd``. ``ci_cd/test_hydra_test_utils.py`` fails when this function's
complete AST or its dependency bindings differ from the canonical one.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from hydra.core.config_store import ConfigStore
from hydra.core.plugins import Plugins
from omegaconf.basecontainer import BaseContainer


@contextmanager
def isolated_hydra_config_store(*, keep: tuple[tuple[str, ...], ...] = ()) -> Iterator[ConfigStore]:
    """Keep Hydra's core plus named dependencies; register the real target inside the context.

    ``keep=(("experiment", "parent.yaml"),)`` retains an explicit ancestor. No other ambient
    application groups are copied: Hydra itself deep-copies the visible registry during composition.
    The singleton stays intact, and teardown restores the original repo and resolver objects even
    when registration or composition raises. This is test-only and does not initialize GlobalHydra.
    """
    # Plugin discovery can register Hydra's launcher/sweeper defaults. Do it before isolating so
    # their one-time registrations remain available to later callers in this pytest worker.
    Plugins.instance()
    store = ConfigStore.instance()
    repo: dict[str, Any] = {
        key: node for key, node in store.repo.items() if key in {"hydra", "_dummy_empty_config_.yaml"}
    }
    for path in keep:
        *parents, name = path
        source = store.repo
        target = repo
        for parent in parents:
            source = source[parent]
            target = target.setdefault(parent, {})
        if isinstance(source[name], dict):
            raise ValueError("keep must name a config leaf, not a registry group")
        target[name] = source[name]

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(store, "repo", copy.deepcopy(repo))
        monkeypatch.setattr(BaseContainer, "_resolvers", copy.deepcopy(BaseContainer._resolvers))
        yield store
