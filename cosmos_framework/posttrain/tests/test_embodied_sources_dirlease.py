# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``DirLeaseSource``: exclusive claims, expiry, fencing, retirement and stuck units."""

from __future__ import annotations

import os
import time

import pytest

from cosmos_framework.posttrain.embodied.source import RetireDisposition
from cosmos_framework.posttrain.embodied.sources.dirlease import DirLeaseSource
from cosmos_framework.posttrain.embodied.unit import EpisodeKey, EpisodeResult, Outcome, UnitResult, WorkUnit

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


def _src(root, owner: str, plan=None, **kw) -> DirLeaseSource:
    return DirLeaseSource(str(root), _plan() if plan is None else plan, owner=owner, **kw)


def _result(unit: WorkUnit, *, landed: bool = True) -> UnitResult:
    episodes = [
        EpisodeResult(key=k, outcome=Outcome.SUCCESS, steps=1, artifact_uri="file:///x" if landed else None)
        for k in unit.episodes
    ]
    return UnitResult(unit.unit_id, episodes, 1.0, 0.1, "host")


def _age(src: DirLeaseSource, unit_id: str, gen: int, seconds: float) -> None:
    """Make generation ``gen``'s claim and heartbeat look ``seconds`` old to the server clock."""
    then = time.time() - seconds
    for kind in ("c", "b"):
        os.utime(os.path.join(src.dir, f"{unit_id}.{kind}{gen:03d}"), (then, then))


def test_two_workers_claim_disjoint_units_until_the_plan_is_exhausted(tmp_path):
    a, b = _src(tmp_path, "a"), _src(tmp_path, "b")
    taken: list[str] = []
    while True:
        got = a.claim(budget_minutes=0) + b.claim(budget_minutes=0)
        if not got:
            break
        taken += [lease.unit.unit_id for lease in got]
    assert sorted(taken) == sorted(a.units)
    assert a.status()["held"] == 4 and a.claimable() == 0


def test_a_worker_with_a_different_plan_is_refused(tmp_path):
    _src(tmp_path, "a")
    with pytest.raises(ValueError, match="plan mismatch"):
        _src(tmp_path, "b", plan=_plan(3))


def test_a_worker_with_the_same_plan_but_different_content_config_is_refused(tmp_path):
    _src(tmp_path, "a", config_sha="checkpoint-a")
    _src(tmp_path, "b", config_sha="checkpoint-a")
    with pytest.raises(ValueError, match="plan mismatch.*content config"):
        _src(tmp_path, "c", config_sha="checkpoint-b")


def test_a_completed_unit_is_retired_once_and_never_handed_out_again(tmp_path):
    a = _src(tmp_path, "a")
    lease = a.claim(budget_minutes=0)[0]
    assert a.complete(lease, _result(lease.unit)) is RetireDisposition.COMPLETED
    assert os.path.exists(os.path.join(a.dir, f"{lease.unit.unit_id}.done"))
    assert lease.unit.unit_id not in {ln.unit.unit_id for ln in _src(tmp_path, "b").claim(budget_minutes=99)}
    assert a.status()["done"] == 1 and a.remaining() == 3


def test_a_result_that_does_not_cover_the_unit_is_refused_and_released(tmp_path):
    a = _src(tmp_path, "a")
    lease = a.claim(budget_minutes=0)[0]
    assert a.complete(lease, _result(lease.unit, landed=False)) is RetireDisposition.INCOMPLETE
    assert a.incomplete == 1
    assert lease.unit.unit_id in {ln.unit.unit_id for ln in _src(tmp_path, "b").claim(budget_minutes=99)}


def test_a_live_lease_is_not_reclaimed_and_an_expired_one_is(tmp_path):
    a, b = _src(tmp_path, "a", lease_seconds=60), _src(tmp_path, "b", lease_seconds=60)
    lease = a.claim(budget_minutes=0)[0]
    uid = lease.unit.unit_id
    assert uid not in {ln.unit.unit_id for ln in b.claim(budget_minutes=99)}

    _age(a, uid, 0, 120)
    stolen = [ln for ln in _src(tmp_path, "c", lease_seconds=60).claim(budget_minutes=99) if ln.unit.unit_id == uid]
    assert len(stolen) == 1 and stolen[0].token.startswith(f"{uid}:g1:")
    assert a.heartbeat([lease]) == []
    assert a.complete(lease, _result(lease.unit)) is RetireDisposition.REVOKED
    assert a.revoked == 1


def test_the_holders_own_ttl_governs_expiry_not_the_reclaimers(tmp_path):
    a = _src(tmp_path, "a", lease_seconds=3600)
    uid = a.claim(budget_minutes=0)[0].unit.unit_id
    _age(a, uid, 0, 120)
    impatient = _src(tmp_path, "b", lease_seconds=1)
    assert uid not in {ln.unit.unit_id for ln in impatient.claim(budget_minutes=99)}


def test_heartbeat_keeps_a_lease_alive_and_silence_lets_it_expire(tmp_path):
    a = _src(tmp_path, "a", lease_seconds=1)
    lease = a.claim(budget_minutes=0)[0]
    uid = lease.unit.unit_id
    time.sleep(1.5)
    assert a.heartbeat([lease]) == [lease]
    assert uid not in {ln.unit.unit_id for ln in _src(tmp_path, "b", lease_seconds=1).claim(budget_minutes=99)}
    time.sleep(1.5)
    assert uid in {ln.unit.unit_id for ln in _src(tmp_path, "c", lease_seconds=1).claim(budget_minutes=99)}


def test_abandon_records_why_and_frees_the_unit_for_others_but_not_at_once_for_itself(tmp_path):
    a = _src(tmp_path, "a")
    lease = a.claim(budget_minutes=0)[0]
    uid = lease.unit.unit_id
    a.abandon(lease, "card fault")
    with open(os.path.join(a.dir, f"{uid}.f000")) as f:
        assert "card fault" in f.read()
    assert uid not in {ln.unit.unit_id for ln in a.claim(budget_minutes=99)}
    assert uid in {ln.unit.unit_id for ln in _src(tmp_path, "b").claim(budget_minutes=99)}


def test_a_unit_handed_back_max_generations_times_is_stuck_with_its_last_reason(tmp_path):
    plan = _plan(1)
    for gen in range(3):
        src = _src(tmp_path, f"w{gen}", plan=plan, max_generations=3)
        (lease,) = src.claim(budget_minutes=0)
        src.abandon(lease, f"failure {gen}")
    status = _src(tmp_path, "observer", plan=plan, max_generations=3).status()
    assert status["stuck"] == 1 and status["unclaimed"] == 0
    assert status["stuck_reasons"] == {plan[0].unit_id: "failure 2"}
    assert _src(tmp_path, "late", plan=plan, max_generations=3).claim(budget_minutes=99) == []


def test_a_deleted_claim_file_revokes_the_holder(tmp_path):
    a = _src(tmp_path, "a")
    lease = a.claim(budget_minutes=0)[0]
    os.unlink(os.path.join(a.dir, f"{lease.unit.unit_id}.c000"))
    assert a.heartbeat([lease]) == []
