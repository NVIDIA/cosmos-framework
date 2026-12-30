# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""``dirlease``'s work plane on an object store, so workers need no shared filesystem.

The protocol is ``sources/dirlease.py``'s, object for file, under ``_work/claims/``::

    <unit>.c000   generation 0's claim: created only if absent, so one claimant wins
    <unit>.b000   generation 0's heartbeat, rewritten by its holder; its store time is liveness
    <unit>.y000   generation 0 handed the unit back, with the reason
    <unit>.done   retired, written only when every episode of the unit is in the index

The claim object is never rewritten; a successor generation appearing is what revokes a holder.
Every age is measured on the store's clock (:meth:`CampaignStore.now`). One claim pass is one
LIST of the claims prefix, because every request is a billed round trip.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from cosmos_framework.posttrain.embodied.campaign_store import CampaignStore, prove_exclusion
from cosmos_framework.posttrain.embodied.registry import register_source
from cosmos_framework.posttrain.embodied.source import Lease, RetireDisposition, check_plan_binding, plan_digest
from cosmos_framework.posttrain.embodied.unit import UnitResult, WorkUnit

DEFAULT_LEASE_SECONDS = 1800.0
MAX_GENERATIONS = 8
DEFAULT_SELF_RETRY_SECONDS = 60.0
CLAIMS = "_work/claims"
PLAN = "_work/plan.sha1"


@dataclass
class _UnitState:
    """What one LIST says about one unit's newest generation."""

    top_gen: int | None = None
    claim_at: float = 0.0
    beat_at: float = 0.0
    yielded: bool = False
    done: bool = False

    @property
    def live_at(self) -> float:
        return max(self.claim_at, self.beat_at)


def _encode(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True) + "\n").encode()


class ObjLeaseSource:
    """A :class:`~embodied.source.UnitSource` over a :class:`CampaignStore`; see the module docstring."""

    def __init__(
        self,
        units: Iterable[WorkUnit],
        *,
        store: CampaignStore,
        owner: str,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        max_generations: int = MAX_GENERATIONS,
        self_retry_seconds: float = DEFAULT_SELF_RETRY_SECONDS,
        config_sha: str = "",
    ) -> None:
        self._store = store
        self.units = {u.unit_id: u for u in units}
        self.owner = owner
        self.lease_seconds = float(lease_seconds)
        self.max_generations = int(max_generations)
        self.self_retry_seconds = float(self_retry_seconds)
        self.config_sha = config_sha
        prove_exclusion(store)
        self.plan_sha = plan_digest(self.units)
        self._bind_plan()
        self._held: dict[str, int] = {}
        self._released_at: dict[str, float] = {}
        self._revoked_ids: set[str] = set()
        self.reclaimed = 0
        self.revoked = 0
        self.incomplete = 0

    def _bind_plan(self) -> None:
        """Publish this plan's binding, or refuse a campaign opened with a different one."""
        mine = {
            "plan_sha1": self.plan_sha,
            "config_sha256": self.config_sha,
            "units": len(self.units),
            "by": self.owner,
        }
        if self._store.create(PLAN, _encode(mine)):
            return
        raw = self._store.read(PLAN)
        check_plan_binding(json.loads(raw) if raw else {}, mine, self._store.uri(PLAN))

    @staticmethod
    def _key(unit_id: str, role: str, gen: int | None = None) -> str:
        return f"{CLAIMS}/{unit_id}.{role if gen is None else f'{role}{gen:03d}'}"

    def _stuck(self, gen: int) -> bool:
        return gen + 1 >= self.max_generations

    def _scan(self, prefix: str = f"{CLAIMS}/") -> dict[str, _UnitState]:
        states: dict[str, _UnitState] = {}
        for key, updated in self._store.list(prefix):
            unit_id, _, suffix = key.rsplit("/", 1)[-1].rpartition(".")
            state = states.setdefault(unit_id, _UnitState())
            if suffix == "done":
                state.done = True
                continue
            role, digits = suffix[:1], suffix[1:]
            if not digits.isdigit() or role not in "cby":
                continue
            gen = int(digits)
            if state.top_gen is None or gen > state.top_gen:
                state.top_gen, state.claim_at, state.beat_at, state.yielded = gen, 0.0, 0.0, False
            if gen != state.top_gen:
                continue
            if role == "c":
                state.claim_at = updated
            elif role == "b":
                state.beat_at = max(state.beat_at, updated)
            else:
                state.yielded = True
        return states

    def _expired(self, unit_id: str, state: _UnitState, now: float) -> bool:
        """Silent for longer than the holder's own TTL (read only once ours has elapsed)."""
        assert state.top_gen is not None
        if now - state.live_at <= self.lease_seconds:
            return False
        raw = self._store.read(self._key(unit_id, "c", state.top_gen))
        ttl = (json.loads(raw) if raw else {}).get("lease_seconds")
        ttl = float(ttl) if isinstance(ttl, (int, float)) and ttl > 0 else self.lease_seconds
        return now - state.live_at > ttl

    def _next_generation(self, unit_id: str, state: _UnitState | None, now: float) -> int | None:
        """The generation this worker would claim, or ``None`` when the unit is not claimable."""
        if state is None or state.top_gen is None:
            return None if state is not None and state.done else 0
        if state.done or self._stuck(state.top_gen):
            return None
        if state.yielded or self._expired(unit_id, state, now):
            return state.top_gen + 1
        return None

    # ── UnitSource ──────────────────────────────────────────────────────────
    def claim(self, *, budget_minutes: float, owner: str = "", prefer: Sequence[str] = ()) -> list[Lease]:
        """Take up to ``budget_minutes`` of work, at least one unit when any is claimable.

        The scan starts at a per-owner offset so concurrent workers do not all contend for one unit.
        """
        del owner, prefer
        ids = sorted(self.units)
        if not ids:
            return []
        states, now = self._scan(), self._store.now()
        start = int(hashlib.sha1(self.owner.encode()).hexdigest(), 16) % len(ids)
        out: list[Lease] = []
        spent = 0.0
        for unit_id in ids[start:] + ids[:start]:
            unit = self.units[unit_id]
            if out and spent + unit.est_minutes > budget_minutes:
                break
            if unit_id in self._held:
                continue
            released = self._released_at.get(unit_id)
            if released is not None and now - released < self.self_retry_seconds:
                continue
            gen = self._next_generation(unit_id, states.get(unit_id), now)
            if gen is None:
                continue
            body = {"unit_id": unit_id, "generation": gen, "owner": self.owner, "lease_seconds": self.lease_seconds}
            if not self._store.create(self._key(unit_id, "c", gen), _encode(body)):
                continue
            self.reclaimed += gen > 0
            self._held[unit_id] = gen
            out.append(Lease(unit, f"{unit_id}:g{gen}:{self.owner}", now + self.lease_seconds))
            spent += unit.est_minutes
        return out

    def _still_ours(self, lease: Lease) -> bool:
        gen = self._held.get(lease.unit.unit_id)
        if gen is None:
            return False
        state = self._scan(f"{CLAIMS}/{lease.unit.unit_id}.").get(lease.unit.unit_id)
        return state is not None and state.top_gen == gen and not state.yielded

    def _revoke(self, unit_id: str) -> None:
        self._held.pop(unit_id, None)
        if unit_id not in self._revoked_ids:
            self._revoked_ids.add(unit_id)
            self.revoked += 1

    def heartbeat(self, leases: Sequence[Lease]) -> list[Lease]:
        """Renew; a lease missing from the result was taken over and must be abandoned."""
        live = []
        for lease in leases:
            unit_id = lease.unit.unit_id
            if not self._still_ours(lease):
                self._revoke(unit_id)
                continue
            self._store.put(self._key(unit_id, "b", self._held[unit_id]), _encode({"owner": self.owner}))
            lease.expires_at = self._store.now() + self.lease_seconds
            live.append(lease)
        return live

    def complete(self, lease: Lease, result: UnitResult) -> RetireDisposition:
        """Write ``.done`` iff this worker still holds the unit and every episode slug is covered."""
        unit_id = lease.unit.unit_id
        if not self._still_ours(lease):
            self._revoke(unit_id)
            return RetireDisposition.REVOKED
        if not {e.slug() for e in lease.unit.episodes} <= result.covered():
            self.incomplete += 1
            self._hand_back(unit_id, "episodes did not land")
            return RetireDisposition.INCOMPLETE
        body = {
            "unit_id": unit_id,
            "owner": self.owner,
            "generation": self._held[unit_id],
            "episodes": len(result.episodes),
            "wall_s": round(result.wall_s, 3),
        }
        # Losing this create means another holder already retired the unit; the work is landed.
        self._store.create(self._key(unit_id, "done"), _encode(body))
        del self._held[unit_id]
        return RetireDisposition.COMPLETED

    def abandon(self, lease: Lease, reason: str) -> None:
        """Hand the unit back now, recording why; the next claimant takes the next generation."""
        if lease.unit.unit_id in self._held:
            self._hand_back(lease.unit.unit_id, reason)

    def _hand_back(self, unit_id: str, reason: str) -> None:
        gen = self._held.pop(unit_id)
        self._store.create(self._key(unit_id, "y", gen), _encode({"owner": self.owner, "reason": str(reason)[:2000]}))
        self._released_at[unit_id] = self._store.now()

    def status(self) -> dict[str, Any]:
        states, now = self._scan(), self._store.now()
        done = held = reclaimable = 0
        stuck: list[str] = []
        for unit_id in self.units:
            state = states.get(unit_id)
            if state is not None and state.done:
                done += 1
            elif state is None or state.top_gen is None:
                continue
            elif self._stuck(state.top_gen):
                stuck.append(unit_id)
            elif state.yielded or self._expired(unit_id, state, now):
                reclaimable += 1
            else:
                held += 1
        stuck.sort()
        return {
            "units": len(self.units),
            "done": done,
            "held": held,
            "reclaimable": reclaimable,
            "stuck": len(stuck),
            "stuck_units": stuck[:20],
            "stuck_reasons": {u: self._last_reason(u, states[u]) for u in stuck[:20]},
            "unclaimed": len(self.units) - done - held - reclaimable - len(stuck),
            "reclaimed_by_me": self.reclaimed,
            "revoked_from_me": self.revoked,
            "incomplete_by_me": self.incomplete,
        }

    def claimable(self) -> int:
        st = self.status()
        return int(st["unclaimed"]) + int(st["reclaimable"])

    def _last_reason(self, unit_id: str, state: _UnitState) -> str:
        assert state.top_gen is not None
        raw = self._store.read(self._key(unit_id, "y", state.top_gen))
        return str((json.loads(raw) if raw else {}).get("reason", ""))[:300]


register_source("objlease", ObjLeaseSource)
