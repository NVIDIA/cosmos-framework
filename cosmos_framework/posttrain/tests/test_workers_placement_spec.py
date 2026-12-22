# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Declarative ``Placement`` spec on ``Sharded`` and the placement-kwargs split."""

from __future__ import annotations

from typing import Any

import pytest

from cosmos_framework.posttrain.roles.core import dispatch as registry
from cosmos_framework.posttrain.workers.worker_group import (
    Placement,
    Sharded,
    WorkerGroup,
    take_placement_kwargs,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_placement_requires_params() -> None:
    with pytest.raises(ValueError, match="Placement.params must name at least one call kwarg"):
        Placement(realize="m:f", params=())


def test_sharded_placement_params_must_not_overlap_select_params() -> None:
    with pytest.raises(ValueError, match="Sharded.placement params overlap select_params"):
        Sharded(select="m:f", select_params=("a", "b"), placement=Placement(realize="m:f", params=("b", "c")))


def test_sharded_placement_must_be_a_placement() -> None:
    with pytest.raises(TypeError):
        Sharded(placement="m:f")  # type: ignore[arg-type]


def test_take_placement_kwargs_is_opt_in_on_presence() -> None:
    spec = Sharded(placement=Placement(realize="m:f", params=("spread", "other")))
    kw: dict[str, Any] = {"group": 2}
    same, present = take_placement_kwargs(spec, kw)
    assert same is kw and present is None

    stripped, present = take_placement_kwargs(spec, {"group": 2, "spread": 3})
    assert stripped == {"group": 2} and present == {"spread": 3}

    kw2: dict[str, Any] = {"spread": 1}
    same2, present2 = take_placement_kwargs(Sharded(), kw2)
    assert same2 is kw2 and present2 is None
    same3, present3 = take_placement_kwargs(None, kw2)
    assert same3 is kw2 and present3 is None


def test_local_worker_group_strips_placement_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        registry.DISPATCH, ("toy", "run", "items"), Sharded(placement=Placement(realize="x:y", params=("spread",)))
    )
    monkeypatch.setitem(registry._SIGNATURES, ("toy", "run"), ("items",))
    seen: dict[str, Any] = {}

    class Body:
        def run(self, items: list[int], *, group: int) -> list[int]:
            seen["group"] = group
            return [i * group for i in items]

    assert WorkerGroup("w", "toy", body=Body()).run([1], group=2, spread=3).result() == [2]
    assert seen == {"group": 2}


def test_local_worker_group_strips_placement_kwargs_when_items_bind_by_keyword(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        registry.DISPATCH, ("toy", "run", "items"), Sharded(placement=Placement(realize="x:y", params=("spread",)))
    )
    monkeypatch.setitem(registry._SIGNATURES, ("toy", "run"), ("items",))
    seen: dict[str, Any] = {}

    class Body:
        def run(self, items: list[int], *, group: int) -> list[int]:
            seen["group"] = group
            return [i * group for i in items]

    assert WorkerGroup("w", "toy", body=Body()).run(items=[1], group=2, spread=3).result() == [2]
    assert seen == {"group": 2}


@pytest.mark.parametrize("realize", ["nocolon", ":f", "m:", "", None, 3])
def test_placement_realize_must_be_a_module_fn_string(realize: Any) -> None:
    with pytest.raises(ValueError, match="Placement.realize must be a 'module:fn' string"):
        Placement(realize=realize, params=("spread",))
