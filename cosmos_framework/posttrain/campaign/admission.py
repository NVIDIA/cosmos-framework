# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A fleet's admission ledger: the worker jobs it asked for, and whether it may ask for more.

A worker job is named by its slot and attempt (``<prefix>-w003-a01``). There are ``max_jobs``
slots; a slot is free when its last job has ended, and may be attempted ``max_attempts`` times.
An attempt is spent when it is reserved, before the create call, so a create that timed out
after succeeding is never retried under the same name.

**Charging.** Every reservation not known to have ended counts against ``max_jobs``: an
unconfirmed create, a queued job, a job the platform reports in a state the adapter does not
know. Under-counting is the dangerous direction -- it oversubscribes a shared reservation. An
unconfirmed reservation -- a create that raised, or one a crashed fleet never sent -- is released
only once two complete listings, each ``never_created_s`` or more after the reservation, have not
shown it: a platform can report an error for a create it went on to perform. Its name is never
reused, and if the platform lists it after all, it is charged again.

**Holds.** Nothing is admitted while a hold stands:

- a shared failure category (``campaign/startup_failure.py``) has ended ``shared_failure_jobs``
  distinct jobs -- it stays until an operator clears it;
- ``max_create_errors`` creates in a row have failed;
- a job is in an unknown state;
- an integrity failure has latched -- the fleet also stops its live workers.

The ledger is a JSON file, replaced atomically and locked for the life of the fleet, so a
restarted fleet resumes its slots, attempts and pinned commit, and a second fleet on the same file
refuses.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Literal, Sequence

from cosmos_framework.posttrain.campaign.platform import Job

TERMINAL = ("ended", "never_created")
INTEGRITY = "integrity"


class LedgerBusy(RuntimeError):
    """Another fleet holds this ledger."""


@dataclass
class Reservation:
    slot: int
    attempt: int
    reserved_at: float
    #: ``unconfirmed`` until the platform lists it; then a :class:`Phase` value; or ``never_created``.
    phase: str = "unconfirmed"
    create_error: str | None = None
    absences: int = 0
    failed: bool = False
    classified: bool = False
    #: Polls on which this failed job's log could not be read.
    log_misses: int = 0


@dataclass
class _State:
    prefix: str
    reservations: dict[str, Reservation] = field(default_factory=dict)
    #: Shared failure category -> the jobs that ended with it.
    failures: dict[str, list[str]] = field(default_factory=dict)
    create_errors: int = 0
    latch: str | None = None
    #: The commit every worker of the fleet runs, pinned on first start.
    code_ref: str | None = None


class Ledger:
    def __init__(self, path: str, state: _State, lock_fd: int) -> None:
        self.path = path
        self._state = state
        self._lock_fd = lock_fd
        self._name = re.compile(rf"^{re.escape(state.prefix)}-w(\d{{3,}})-a(\d{{2,}})$")

    @classmethod
    def open(cls, path: str, *, prefix: str) -> Ledger:
        """Lock and load ``path``, or start an empty ledger there. Raises :class:`LedgerBusy`."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fd = os.open(f"{path}.lock", os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise LedgerBusy(f"another fleet holds {path}") from None
        state = _State(prefix=prefix)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
            if raw["prefix"] != prefix:
                os.close(fd)
                raise ValueError(f"{path} is the ledger of fleet {raw['prefix']!r}, not {prefix!r}")
            reservations = {name: Reservation(**r) for name, r in raw.pop("reservations").items()}
            state = _State(**{**raw, "reservations": reservations})
        return cls(path, state, fd)

    def close(self) -> None:
        if self._lock_fd >= 0:
            os.close(self._lock_fd)
            self._lock_fd = -1

    def save(self) -> None:
        tmp = f"{self.path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(asdict(self._state), f, indent=1, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    # ── reading ──────────────────────────────────────────────────────────────
    @property
    def latch(self) -> str | None:
        return self._state.latch

    @property
    def code_ref(self) -> str | None:
        return self._state.code_ref

    def reservations(self) -> dict[str, Reservation]:
        return dict(self._state.reservations)

    def charged(self) -> int:
        return sum(r.phase not in TERMINAL for r in self._state.reservations.values())

    def holds(self, *, shared_failure_jobs: int, max_create_errors: int) -> list[str]:
        st = self._state
        out = [f"integrity failure: {st.latch}"] if st.latch else []
        out += [
            f"{category} ended {len(jobs)} jobs ({', '.join(jobs[:3])})"
            for category, jobs in sorted(st.failures.items())
            if len(jobs) >= shared_failure_jobs
        ]
        if st.create_errors >= max_create_errors:
            out.append(f"{st.create_errors} creates failed in a row")
        out += [f"{name} is in an unknown state" for name, r in st.reservations.items() if r.phase == "unknown"]
        return out

    def free_slots(self, max_jobs: int, max_attempts: int) -> list[int]:
        busy = {r.slot for r in self._state.reservations.values() if r.phase not in TERMINAL}
        return [s for s in range(max_jobs) if s not in busy and self._attempts(s) < max_attempts]

    def exhausted(self, max_jobs: int, max_attempts: int) -> bool:
        return self.charged() == 0 and not self.free_slots(max_jobs, max_attempts)

    def unclassified_failures(self) -> list[str]:
        return [n for n, r in self._state.reservations.items() if r.phase == "ended" and r.failed and not r.classified]

    def _attempts(self, slot: int) -> int:
        return 1 + max((r.attempt for r in self._state.reservations.values() if r.slot == slot), default=-1)

    # ── writing ──────────────────────────────────────────────────────────────
    def observe(self, jobs: Sequence[Job], now: float, *, never_created_s: float) -> None:
        """Fold in one complete listing of the fleet's jobs."""
        listed = {job.name: job for job in jobs}
        for name, job in listed.items():
            match = self._name.match(name)
            if match is None:
                continue
            r = self._state.reservations.setdefault(name, Reservation(int(match[1]), int(match[2]), reserved_at=now))
            r.phase, r.failed, r.absences = job.phase.value, job.failed, 0  # a listing wins, even after a release
        for name, r in self._state.reservations.items():
            if name in listed or r.phase in TERMINAL:
                continue
            if r.phase != "unconfirmed":
                r.phase = "ended"  # listed before, gone now: the platform removed a finished job
            elif now - r.reserved_at >= never_created_s:
                r.absences += 1
                if r.absences >= 2:
                    r.phase = "never_created"

    def pin_code_ref(self, sha: str) -> None:
        """Record the fleet's commit; a restarted fleet must resume on the same one."""
        if self._state.code_ref not in (None, sha):
            raise ValueError(f"this ledger's workers run {self._state.code_ref}, not {sha}")
        self._state.code_ref = sha

    def log_missing(self, name: str) -> int:
        """Count a poll on which ``name``'s log could not be read; returns the count."""
        r = self._state.reservations[name]
        r.log_misses += 1
        return r.log_misses

    def reserve(self, slot: int, now: float) -> str:
        """Spend the slot's next attempt and persist it; returns the job name to create."""
        attempt = self._attempts(slot)
        name = f"{self._state.prefix}-w{slot:03d}-a{attempt:02d}"
        self._state.reservations[name] = Reservation(slot, attempt, reserved_at=now)
        self.save()
        return name

    def created(self, name: str) -> None:
        self._state.create_errors = 0

    def create_failed(self, name: str, error: str) -> None:
        self._state.reservations[name].create_error = error[:500]
        self._state.create_errors += 1

    def record(
        self, name: str, kind: Literal["integrity", "shared"] | None, detail: str = "", *, from_log: bool = True
    ) -> None:
        """Record what ended ``name``: an integrity failure latches, a shared one counts toward a hold.

        A create error is recorded with ``from_log=False``: the create may have gone through, so the
        job's own log is still read if it later fails.
        """
        if from_log and name in self._state.reservations:
            self._state.reservations[name].classified = True
        if kind == "integrity" and self._state.latch is None:
            self._state.latch = f"{name}: {detail}"
        elif kind == "shared":
            jobs = self._state.failures.setdefault(detail, [])
            if name not in jobs:
                jobs.append(name)

    def clear(self, hold: str) -> None:
        """Clear a shared failure category, ``create`` for the create-error run, or ``integrity``."""
        if hold == INTEGRITY:
            self._state.latch = None
        elif hold == "create":
            self._state.create_errors = 0
        elif self._state.failures.pop(hold, None) is None:
            raise KeyError(f"no hold {hold!r}; holds are {[INTEGRITY, 'create', *self._state.failures]}")
