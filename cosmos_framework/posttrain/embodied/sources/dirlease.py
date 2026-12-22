# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A :class:`~embodied.source.UnitSource` shared by any number of workers through one directory.

Every worker is constructed with the same unit list. ``unit_id`` is a content digest, so equal
plans give equal ids and the id is the cross-worker claim key. Claims live in
``<root>/_work/claims/``::

    <unit>.c000   generation 0's claim (holder identity, its lease TTL)
    <unit>.b000   generation 0's heartbeat; its mtime is the liveness signal
    <unit>.f000   why generation 0 handed the unit back (diagnostic only)
    <unit>.c001   a takeover from generation 0
    <unit>.done   retired; a cache over the sink's READY markers

The holder is whoever wrote the highest ``.cNNN``. Taking over from generation ``G`` means winning
the exclusive create of ``.c{G+1}``, so concurrent reclaimers cannot both win: ``link(2)`` is the
compare-and-swap, while ``os.replace`` is not (two replaces onto one path both succeed).

Cross-host liveness is undecidable, so expiry is time-based. Every timestamp is a file mtime and
"now" is the mtime of a probe file this worker touches, so both sides of a comparison come from the
file server's clock and worker clock skew cancels. A local ``/proc`` check is only an accelerator
for a holder on this host and PID namespace.

A unit handed back ``max_generations`` times is a crash loop rather than contention; it is left
claimed and reported as ``stuck`` instead of burning further workers.
"""

from __future__ import annotations

import errno
import hashlib
import itertools
import json
import os
import re
import socket
import sys
from typing import Any, Iterable, Mapping, Sequence

from cosmos_framework.posttrain.embodied.registry import register_source
from cosmos_framework.posttrain.embodied.source import Lease, RetireDisposition, check_plan_binding, plan_digest
from cosmos_framework.posttrain.embodied.unit import UnitResult, WorkUnit

#: Must exceed the longest silent stretch of a healthy worker (a scene build plus a heartbeat
#: interval). Too short reclaims live work; too long only delays recovery, so it errs long.
DEFAULT_LEASE_SECONDS = 1800.0
MAX_GENERATIONS = 8
#: A worker will not re-take a unit it handed back for this long. Without it one worker burns
#: every generation of a failing unit within a second, and ``stuck`` stops meaning "several
#: workers tried this".
DEFAULT_SELF_RETRY_SECONDS = 60.0

_HOST = re.sub(r"[^A-Za-z0-9_.-]", "-", socket.gethostname() or "unknown")[:63]
_TMP_COUNTER = itertools.count()


# ── holder identity ─────────────────────────────────────────────────────────
def _read_text(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def _starttime_ticks(pid: int) -> int:
    """Field 22 of ``/proc/<pid>/stat``; split after the last ``)`` since names may contain spaces."""
    with open(f"/proc/{pid}/stat", "rb") as f:
        return int(f.read().decode("utf-8", "replace").rsplit(")", 1)[1].split()[19])


def _argv_sha(pid: int) -> str:
    return hashlib.sha256(_read_text(f"/proc/{pid}/cmdline").encode()).hexdigest()


def _pid_ns() -> int:
    """Inode of this PID namespace. Pods on one node can share a hostname but not PID numbers."""
    try:
        return os.stat("/proc/self/ns/pid").st_ino
    except OSError:
        return 0


def _identity(owner: str) -> dict[str, Any]:
    pid = os.getpid()
    try:
        start = _starttime_ticks(pid)
    except (OSError, ValueError, IndexError):
        start = -1
    return {
        "owner": owner,
        "host": _HOST,
        "pid_ns": _pid_ns(),
        "boot_id": _read_text("/proc/sys/kernel/random/boot_id").strip(),
        "pid": pid,
        "starttime_ticks": start,
        "argv_sha256": _argv_sha(pid),
        "argv": " ".join(sys.argv)[:400],
    }


def _alive(ident: Mapping[str, Any]) -> bool | None:
    """Whether a claim's holder process still runs: True, False, or None for cannot-tell.

    Only a holder in this host's PID namespace can be judged; every other answer is None, and
    callers must treat None as alive.
    """
    ns = _pid_ns()
    if ident.get("host") != _HOST or not ns or ident.get("pid_ns") != ns:
        return None
    boot_id = _read_text("/proc/sys/kernel/random/boot_id").strip()
    if boot_id and ident.get("boot_id") and ident["boot_id"] != boot_id:
        return False
    pid = ident.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        # A recycled PID has a later start time; a recycled PID of the same program differs in argv.
        if _starttime_ticks(pid) != ident.get("starttime_ticks"):
            return False
        if ident.get("argv_sha256") and _argv_sha(pid) != ident["argv_sha256"]:
            return False
    except (OSError, ValueError, IndexError):
        return False
    return True


class DirLeaseSource:
    """A directory of claim files under ``<root>/_work``; see the module docstring."""

    def __init__(
        self,
        root: str,
        units: Iterable[WorkUnit],
        *,
        owner: str = "",
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        max_generations: int = MAX_GENERATIONS,
        self_retry_seconds: float = DEFAULT_SELF_RETRY_SECONDS,
        config_sha: str = "",
    ) -> None:
        self.root = str(root)
        self.units = {u.unit_id: u for u in units}
        self.owner = owner or f"{_HOST}-{os.getpid()}"
        self.lease_seconds = float(lease_seconds)
        self.max_generations = int(max_generations)
        self.self_retry_seconds = float(self_retry_seconds)
        #: Digest of the settings that change what an episode contains (``CollectConfig.content_sha``).
        self.config_sha = config_sha
        self.dir = os.path.join(self.root, "_work", "claims")
        os.makedirs(self.dir, exist_ok=True)
        self._now_probe = os.path.join(self.dir, f".now-{_HOST}-{os.getpid()}")
        self.plan_sha = plan_digest(self.units)
        self._bind_plan()
        #: unit_id -> (generation, inode, mtime_ns) of the claim file this worker created.
        self._held: dict[str, tuple[int, int, int]] = {}
        #: unit_id -> server time this worker handed it back.
        self._released_at: dict[str, float] = {}
        self._revoked_ids: set[str] = set()
        self.reclaimed = 0
        self.revoked = 0
        self.incomplete = 0

    def _bind_plan(self) -> None:
        """Publish this plan's binding, or refuse a campaign opened with a different one."""
        path = os.path.join(self.root, "_work", "plan.sha1")
        mine = {
            "plan_sha1": self.plan_sha,
            "config_sha256": self.config_sha,
            "units": len(self.units),
            "by": self.owner,
        }
        if self._create_exclusive(path, json.dumps(mine, sort_keys=True)):
            return
        try:
            with open(path, encoding="utf-8") as f:
                published = json.load(f)
        except (OSError, ValueError):
            return  # a torn marker must not lock every worker out of the campaign
        check_plan_binding(published, mine, self.root)

    # ── paths and primitives ────────────────────────────────────────────────
    def _path(self, unit_id: str, kind: str, gen: int | None = None) -> str:
        suffix = "done" if kind == "done" else f"{kind}{gen:03d}"
        return os.path.join(self.dir, f"{unit_id}.{suffix}")

    def _create_exclusive(self, path: str, body: str) -> bool:
        """Create ``path`` holding ``body`` iff it does not exist; return whether this call created it.

        Written to a private file first and published with ``link(2)``, so the name never appears
        with partial content -- an ``O_EXCL`` create would expose an empty file for milliseconds.
        """
        tmp = os.path.join(self.dir, f".mk-{_HOST}-{os.getpid()}-{next(_TMP_COUNTER):06d}")
        # O_EXCL: a tmp name left by a killed worker is hard-linked to a live claim, and
        # truncating it would empty that claim.
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            try:
                os.write(fd, (body + "\n").encode())
                os.fsync(fd)
            finally:
                os.close(fd)
            try:
                os.link(tmp, path)
                return True
            except OSError as exc:
                if exc.errno != errno.EEXIST:
                    raise
                # NFS retries an unacknowledged LINK and answers EEXIST to the client that won,
                # so compare inodes rather than trusting the errno.
                try:
                    return os.stat(path).st_ino == os.stat(tmp).st_ino
                except OSError:
                    return False
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def _server_now(self) -> float:
        fd = os.open(self._now_probe, os.O_CREAT | os.O_WRONLY, 0o644)
        os.close(fd)
        os.utime(self._now_probe, None)
        return os.stat(self._now_probe).st_mtime

    def _top_gen(self, unit_id: str) -> int | None:
        """Highest existing generation, by a bounded ``stat`` ladder (a listing is O(directory))."""
        top = None
        for gen in range(self.max_generations + 1):
            if not os.path.exists(self._path(unit_id, "c", gen)):
                break
            top = gen
        return top

    @staticmethod
    def _read(path: str) -> dict[str, Any] | None:
        """A torn or missing record reads as None: an unknown holder, still subject to expiry."""
        try:
            with open(path, "rb") as f:
                obj = json.loads(f.read().decode("utf-8"))
        except (OSError, ValueError):
            return None
        return obj if isinstance(obj, dict) else None

    def _expired(self, unit_id: str, gen: int, holder: Mapping[str, Any], now: float) -> bool:
        """Is generation ``gen`` reclaimable?

        Uses the holder's own TTL from its claim: a reclaimer with a short lease must not evict
        holders that declared a long one.
        """
        ttl = holder.get("lease_seconds")
        ttl = float(ttl) if isinstance(ttl, (int, float)) and ttl > 0 else self.lease_seconds
        if _alive(holder) is False:
            return True
        newest, answered = 0.0, 0
        for path in (self._path(unit_id, "b", gen), self._path(unit_id, "c", gen)):
            try:
                newest = max(newest, os.stat(path).st_mtime)
                answered += 1
            except FileNotFoundError:
                pass
            except OSError:
                return False  # ESTALE/EIO is not evidence the holder is gone
        if answered == 0 or newest <= 0.0:
            return True  # removed, or released by the holder with utime(0)
        return now - newest > ttl

    def _stuck(self, gen: int) -> bool:
        return gen + 1 >= self.max_generations

    # ── UnitSource ──────────────────────────────────────────────────────────
    def claim(self, *, budget_minutes: float, owner: str = "", prefer: Sequence[str] = ()) -> list[Lease]:
        """Take up to ``budget_minutes`` of work, at least one unit when any is claimable.

        The scan starts at a per-owner offset so concurrent workers do not all contend for the
        first unit. ``prefer`` is accepted and ignored.
        """
        del owner, prefer
        ids = sorted(self.units)
        if not ids:
            return []
        start = int(hashlib.sha1(self.owner.encode()).hexdigest(), 16) % len(ids)
        now = self._server_now()
        out: list[Lease] = []
        spent = 0.0
        for unit_id in ids[start:] + ids[:start]:
            unit = self.units[unit_id]
            if out and spent + unit.est_minutes > budget_minutes:
                break
            if os.path.exists(self._path(unit_id, "done")):
                continue
            gen = self._top_gen(unit_id)
            if gen is None:
                lease = self._take(unit, 0)
            else:
                if self._stuck(gen):
                    continue
                holder = self._read(self._path(unit_id, "c", gen)) or {}
                if holder.get("owner") == self.owner:
                    if self._held.get(unit_id, (None,))[0] == gen:
                        continue
                    released = self._released_at.get(unit_id)
                    if released is not None and now - released < self.self_retry_seconds:
                        continue
                if not self._expired(unit_id, gen, holder, now):
                    continue
                lease = self._take(unit, gen + 1)
                self.reclaimed += lease is not None
            if lease is not None:
                out.append(lease)
                spent += unit.est_minutes
        return out

    def _take(self, unit: WorkUnit, gen: int) -> Lease | None:
        path = self._path(unit.unit_id, "c", gen)
        body = {
            **_identity(self.owner),
            "unit_id": unit.unit_id,
            "generation": gen,
            "lease_seconds": self.lease_seconds,
        }
        if not self._create_exclusive(path, json.dumps(body, sort_keys=True)):
            return None
        # The fencing token is minted from the file just created, never before the create.
        st = os.stat(path)
        self._held[unit.unit_id] = (gen, st.st_ino, st.st_mtime_ns)
        self._touch_beat(unit.unit_id, gen)
        token = f"{unit.unit_id}:g{gen}:{self.owner}:{st.st_ino}:{st.st_mtime_ns}"
        return Lease(unit, token, self._server_now() + self.lease_seconds)

    def _touch_beat(self, unit_id: str, gen: int) -> None:
        path = self._path(unit_id, "b", gen)
        try:
            os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o644))
            os.utime(path, None)
        except OSError:
            pass  # a missed beat only ages the lease

    def _still_ours(self, lease: Lease) -> bool:
        """No successor generation exists, and our claim is still the file we created."""
        unit_id = lease.unit.unit_id
        held = self._held.get(unit_id)
        if held is None:
            return False
        gen, ino, mtime_ns = held
        if os.path.exists(self._path(unit_id, "c", gen + 1)):
            return False
        try:
            st = os.stat(self._path(unit_id, "c", gen))
        except FileNotFoundError:
            return False  # deleted: the next claimant would start again at generation 0
        except OSError:
            return True  # undecidable is not revoked
        return (st.st_ino, st.st_mtime_ns) == (ino, mtime_ns)

    def _revoke(self, unit_id: str) -> None:
        self._held.pop(unit_id, None)
        if unit_id not in self._revoked_ids:
            self._revoked_ids.add(unit_id)
            self.revoked += 1

    def heartbeat(self, leases: Sequence[Lease]) -> list[Lease]:
        """Renew; a lease missing from the result was taken over and must be abandoned."""
        now = self._server_now()
        live = []
        for lease in leases:
            if not self._still_ours(lease):
                self._revoke(lease.unit.unit_id)
                continue
            self._touch_beat(lease.unit.unit_id, self._held[lease.unit.unit_id][0])
            lease.expires_at = now + self.lease_seconds
            live.append(lease)
        return live

    def complete(self, lease: Lease, result: UnitResult) -> RetireDisposition:
        """Write ``.done`` iff this worker still holds the unit and every episode slug is covered.

        ``.done`` is the only dispatch filter, so it is written on evidence (``result.covered()``),
        never on belief. Losing it costs a re-run in which ``already_landed`` skips every episode.
        """
        unit_id = lease.unit.unit_id
        if not self._still_ours(lease):
            self._revoke(unit_id)
            return RetireDisposition.REVOKED
        gen = self._held[unit_id][0]
        if not {e.slug() for e in lease.unit.episodes} <= result.covered():
            self.incomplete += 1
            del self._held[unit_id]
            self._release(unit_id, gen)
            return RetireDisposition.INCOMPLETE
        body = {
            "unit_id": unit_id,
            "owner": self.owner,
            "generation": gen,
            "episodes": len(result.episodes),
            "error": result.error,
            "wall_s": round(result.wall_s, 3),
        }
        path = self._path(unit_id, "done")
        tmp = f"{path}.tmp-{_HOST}-{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(body, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        del self._held[unit_id]
        return RetireDisposition.COMPLETED

    def abandon(self, lease: Lease, reason: str) -> None:
        """Hand the unit back now: record why, then expire our own markers.

        The claim files are kept (not unlinked) so the generation count survives and a unit that
        fails everywhere becomes ``stuck`` instead of being re-dispatched forever.
        """
        held = self._held.pop(lease.unit.unit_id, None)
        if held is None:
            return
        unit_id, gen = lease.unit.unit_id, held[0]
        record = {"unit_id": unit_id, "generation": gen, "owner": self.owner, "reason": str(reason)[:2000]}
        try:
            with open(self._path(unit_id, "f", gen), "w", encoding="utf-8") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")
        except OSError:
            pass  # diagnostics must not turn an abandon into a raise
        self._release(unit_id, gen)

    def _release(self, unit_id: str, gen: int) -> None:
        for path in (self._path(unit_id, "b", gen), self._path(unit_id, "c", gen)):
            try:
                os.utime(path, (0, 0))
            except OSError:
                pass
        try:
            self._released_at[unit_id] = self._server_now()
        except OSError:
            self._released_at.pop(unit_id, None)

    def status(self) -> dict[str, Any]:
        now = self._server_now()
        done = held = reclaimable = 0
        stuck: list[str] = []
        for unit_id in self.units:
            if os.path.exists(self._path(unit_id, "done")):
                done += 1
                continue
            gen = self._top_gen(unit_id)
            if gen is None:
                continue
            if self._stuck(gen):
                stuck.append(unit_id)
            elif self._expired(unit_id, gen, self._read(self._path(unit_id, "c", gen)) or {}, now):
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
            "stuck_reasons": {u: self._last_failure(u) for u in stuck[:20]},
            "unclaimed": len(self.units) - done - held - reclaimable - len(stuck),
            "reclaimed_by_me": self.reclaimed,
            "revoked_from_me": self.revoked,
            "incomplete_by_me": self.incomplete,
        }

    def claimable(self) -> int:
        st = self.status()
        return int(st["unclaimed"]) + int(st["reclaimable"])

    def remaining(self) -> int:
        """Units without ``.done``, including stuck ones. Not a loop condition; see :meth:`claimable`."""
        return sum(1 for u in self.units if not os.path.exists(self._path(u, "done")))

    def _last_failure(self, unit_id: str) -> str:
        for gen in range(self.max_generations, -1, -1):
            record = self._read(self._path(unit_id, "f", gen))
            if record:
                return str(record.get("reason", ""))[:300]
        return ""


register_source("dirlease", DirLeaseSource)
