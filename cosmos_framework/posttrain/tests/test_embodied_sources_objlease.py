# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``ObjLeaseSource``: dirlease's work plane over a campaign store, on the store's clock."""

from __future__ import annotations

import pytest

from cosmos_framework.posttrain.embodied.campaign_store import ExclusionError
from cosmos_framework.posttrain.embodied.source import RetireDisposition
from cosmos_framework.posttrain.embodied.sources.objlease import ObjLeaseSource
from cosmos_framework.posttrain.embodied.unit import EpisodeKey, EpisodeResult, Outcome, UnitResult, WorkUnit
from cosmos_framework.posttrain.tests.helpers.campaign_store_fake import FakeCampaignStore

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _plan(n: int = 4) -> list[WorkUnit]:
    return [
        WorkUnit.make(
            suite="demo",
            scenario={"task": "t", "max_steps": 4},
            episodes=(EpisodeKey(suite="demo", task="t", instance=i, seed=0),),
            est_minutes=1.0,
        )
        for i in range(n)
    ]


def _src(store, owner: str, plan=None, **kw) -> ObjLeaseSource:
    return ObjLeaseSource(_plan() if plan is None else plan, store=store, owner=owner, **kw)


def _result(unit: WorkUnit, *, landed: bool = True) -> UnitResult:
    episodes = [
        EpisodeResult(key=k, outcome=Outcome.SUCCESS, steps=1, artifact_uri="fake://x" if landed else None)
        for k in unit.episodes
    ]
    return UnitResult(unit.unit_id, episodes, 1.0, 0.1, "host")


def _ids(leases) -> set[str]:
    return {lease.unit.unit_id for lease in leases}


def test_two_workers_claim_disjoint_units_until_the_plan_is_exhausted():
    store = FakeCampaignStore()
    a, b = _src(store, "a"), _src(store, "b")
    taken: list[str] = []
    while got := a.claim(budget_minutes=0) + b.claim(budget_minutes=0):
        taken += [lease.unit.unit_id for lease in got]
    assert sorted(taken) == sorted(a.units)
    assert a.status()["held"] == 4 and a.claimable() == 0


def test_a_claim_pass_is_one_list_however_many_units():
    store = FakeCampaignStore()
    src = _src(store, "a", plan=_plan(50))
    store.calls.clear()
    src.claim(budget_minutes=0)
    assert store.calls.count("list") == 1


def test_a_store_that_does_not_exclude_is_refused_at_construction():
    with pytest.raises(ExclusionError):
        _src(FakeCampaignStore(excludes=False), "a")


def test_a_worker_with_a_different_plan_is_refused():
    store = FakeCampaignStore()
    _src(store, "a")
    with pytest.raises(ValueError, match="plan mismatch"):
        _src(store, "b", plan=_plan(3))


def test_a_completed_unit_is_retired_and_never_handed_out_again():
    store = FakeCampaignStore()
    a = _src(store, "a")
    lease = a.claim(budget_minutes=0)[0]
    assert a.complete(lease, _result(lease.unit)) is RetireDisposition.COMPLETED
    assert lease.unit.unit_id not in _ids(_src(store, "b").claim(budget_minutes=99))
    assert a.status()["done"] == 1


def test_a_result_that_does_not_cover_the_unit_is_refused_and_handed_back():
    store = FakeCampaignStore()
    a = _src(store, "a")
    lease = a.claim(budget_minutes=0)[0]
    assert a.complete(lease, _result(lease.unit, landed=False)) is RetireDisposition.INCOMPLETE
    assert lease.unit.unit_id in _ids(_src(store, "b").claim(budget_minutes=99))


def test_expiry_is_judged_on_the_store_clock_and_revokes_the_silent_holder():
    store = FakeCampaignStore()
    a = _src(store, "a", lease_seconds=60)
    lease = a.claim(budget_minutes=0)[0]
    uid = lease.unit.unit_id
    store.clock += 30
    assert uid not in _ids(_src(store, "b", lease_seconds=60).claim(budget_minutes=99))
    store.clock += 60
    stolen = [ln for ln in _src(store, "c", lease_seconds=60).claim(budget_minutes=99) if ln.unit.unit_id == uid]
    assert len(stolen) == 1 and stolen[0].token.startswith(f"{uid}:g1:")
    assert a.heartbeat([lease]) == []
    assert a.complete(lease, _result(lease.unit)) is RetireDisposition.REVOKED


def test_heartbeats_keep_a_lease_alive():
    store = FakeCampaignStore()
    a = _src(store, "a", lease_seconds=60)
    lease = a.claim(budget_minutes=0)[0]
    for _ in range(3):
        store.clock += 50
        assert a.heartbeat([lease]) == [lease]
    assert lease.unit.unit_id not in _ids(_src(store, "b", lease_seconds=60).claim(budget_minutes=99))


def test_the_holders_own_ttl_governs_expiry_not_the_reclaimers():
    store = FakeCampaignStore()
    uid = _src(store, "a", lease_seconds=3600).claim(budget_minutes=0)[0].unit.unit_id
    store.clock += 120
    assert uid not in _ids(_src(store, "b", lease_seconds=60).claim(budget_minutes=99))


def test_abandon_frees_the_unit_for_others_but_not_at_once_for_itself():
    store = FakeCampaignStore()
    a = _src(store, "a")
    lease = a.claim(budget_minutes=0)[0]
    uid = lease.unit.unit_id
    a.abandon(lease, "card fault")
    assert uid not in _ids(a.claim(budget_minutes=99))
    assert uid in _ids(_src(store, "b").claim(budget_minutes=99))


def test_a_unit_handed_back_max_generations_times_is_stuck_with_its_last_reason():
    store, plan = FakeCampaignStore(), _plan(1)
    for gen in range(3):
        src = _src(store, f"w{gen}", plan=plan, max_generations=3)
        (lease,) = src.claim(budget_minutes=0)
        src.abandon(lease, f"failure {gen}")
    status = _src(store, "observer", plan=plan, max_generations=3).status()
    assert (status["stuck"], status["unclaimed"]) == (1, 0)
    assert status["stuck_reasons"] == {plan[0].unit_id: "failure 2"}
    assert _src(store, "late", plan=plan, max_generations=3).claim(budget_minutes=99) == []
