# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Keep a campaign's collection workers running, one single-GPU job per worker, until the plan is done.

A multi-worker job is gang-scheduled -- 40 workers wait for 40 free nodes, which on a busy cluster
can be forever -- so a campaign runs as independent one-GPU jobs that each pull units from the work
plane (``embodied/sources``). The fleet hands out no work; it decides how many workers exist::

    each poll:  list the fleet's jobs          (unreadable -> act on nothing)
                read the work plane's status   (unreadable -> act on nothing)
                fold both into the ledger, classify jobs that failed
                done?   COMPLETE | STUCK | EXHAUSTED | LATCHED (STUCK and LATCHED once no worker is charged)
                nothing claimable -> stop queued workers; held -> admit nothing
                admit min(max_jobs, claimable) - charged, at most ``batch`` per poll

Admission is the ledger's (``campaign/admission.py``), placement the deny list's
(``campaign/nodes.py``), and the platform a :class:`~campaign.platform.JobPlatform`. The fleet
stops only jobs its ledger owns, whatever else matches its name prefix.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Callable, Literal, Mapping

from cosmos_framework.posttrain.campaign.admission import Ledger
from cosmos_framework.posttrain.campaign.nodes import allowed_nodes, denied_nodes
from cosmos_framework.posttrain.campaign.platform import Job, JobPlatform, Phase, PlatformUnavailable
from cosmos_framework.posttrain.campaign.startup_failure import classify
from cosmos_framework.posttrain.config.fleet import FleetConfig

#: Polls a failed job's log may stay unreadable before the job is recorded without a category.
LOG_READS = 5


class Verdict(str, Enum):
    COMPLETE = "complete"
    #: Nothing left to hand out but units the work plane refuses (``max_generations`` spent), and no worker is left.
    STUCK = "stuck"
    #: Every slot spent its attempts and no worker is left.
    EXHAUSTED = "exhausted"
    #: An integrity failure; every worker was stopped and has ended.
    LATCHED = "latched"


class Fleet:
    def __init__(
        self,
        cfg: FleetConfig,
        platform: JobPlatform,
        ledger: Ledger,
        status: Callable[[], Mapping[str, Any]],
        *,
        clock: Callable[[], float] = time.time,
        log: Callable[[str], None] = print,
        pod_log: Callable[[str], str | None] | None = None,
    ) -> None:
        """``status`` is the work plane's ``UnitSource.status``, read as the workers see it.

        ``pod_log`` reads a job's log as the worker shipped it (``campaign/pod_log.py``), before the platform's.
        """
        self.cfg = cfg
        self.platform = platform
        self.ledger = ledger
        self.status = status
        self.clock = clock
        self.log = log
        self.pod_log = pod_log

    def run(self, sleep: Callable[[float], None] = time.sleep) -> Verdict:
        while (verdict := self.step()) is None:
            sleep(self.cfg.poll_s)
        self.log(f"[fleet] {verdict.value}")
        return verdict

    def step(self) -> Verdict | None:
        """One poll. Returns a verdict when the fleet is finished."""
        cfg, ledger = self.cfg, self.ledger
        try:
            jobs = self.platform.list_jobs(f"{cfg.name}-")
            st = self.status()
        except PlatformUnavailable as exc:
            self.log(f"[fleet] platform unreadable ({exc}); acting on nothing this poll")
            return None
        except Exception as exc:  # noqa: BLE001 -- a work plane we cannot read admits nothing
            self.log(f"[fleet] work plane unreadable ({exc!r}); acting on nothing this poll")
            return None
        ledger.observe(jobs, self.clock(), never_created_s=cfg.never_created_s)
        self._classify_failures()
        ledger.save()

        owned = ledger.reservations()
        live = [job for job in jobs if job.name in owned and job.phase is not Phase.ENDED]
        claimable = int(st["unclaimed"]) + int(st["reclaimable"])
        self.log(
            f"[fleet] {st['done']}/{st['units']} units done, {st['held']} held, {claimable} claimable, "
            f"{st['stuck']} stuck | {len(live)} live jobs, {ledger.charged()} charged"
        )
        if ledger.latch:
            # A pending create may still turn into a worker, so stop until nothing is charged.
            unstopped = self._stop(live)
            if unstopped or ledger.charged():
                self.log(
                    f"[fleet] integrity failure: {ledger.charged()} workers not yet ended, "
                    f"{len(unstopped)} stops failed; stopping again next poll"
                )
                return None
            self.log(f"[fleet] integrity failure, every worker has ended: {ledger.latch}")
            return Verdict.LATCHED
        if st["done"] >= st["units"]:
            return Verdict.COMPLETE
        if claimable == 0:
            self._stop([job for job in live if job.phase is Phase.QUEUED])  # each would start, find nothing, and exit
            # A charged worker may hold a stuck unit's last generation and still finish it.
            if st["held"] == 0 and st["stuck"] and not ledger.charged():
                self.log(f"[fleet] stuck units: {st.get('stuck_reasons', {})}")
                return Verdict.STUCK
            return None
        if ledger.exhausted(cfg.max_jobs, cfg.max_attempts):
            return Verdict.EXHAUSTED
        holds = self._holds()
        for hold in holds:
            self.log(f"[fleet] admitting nothing: {hold}")
        if not holds:
            self._admit(min(cfg.max_jobs, claimable) - ledger.charged())
        return None

    def _stop(self, jobs: list[Job]) -> list[str]:
        """Stops every job, returning the names whose stop failed. One failure does not skip the rest."""
        failed = []
        for job in jobs:
            try:
                self.platform.cancel_job(job.name)
            except Exception as exc:  # noqa: BLE001 -- a job still listed live is stopped again next poll
                self.log(f"[fleet] stop {job.name} failed: {exc!r}")
                failed.append(job.name)
        return failed

    def _holds(self) -> list[str]:
        return self.ledger.holds(
            shared_failure_jobs=self.cfg.shared_failure_jobs, max_create_errors=self.cfg.max_create_errors
        )

    def _admit(self, want: int) -> None:
        cfg, ledger = self.cfg, self.ledger
        slots = ledger.free_slots(cfg.max_jobs, cfg.max_attempts)[: max(0, min(want, cfg.batch))]
        if not slots:
            return
        nodes = self._placement()
        for slot in slots:
            if holds := self._holds():  # a create error in this batch may have raised one
                self.log(f"[fleet] admitting nothing more: {holds[0]}")
                break
            name = ledger.reserve(slot, self.clock())
            try:
                self.platform.create_job(name, nodes=nodes)
            except Exception as exc:  # noqa: BLE001 -- the attempt is spent either way; the ledger keeps the error
                ledger.create_failed(name, str(exc))
                self._record(name, str(exc), from_log=False)
                self.log(f"[fleet] create {name} failed: {exc}")
            else:
                ledger.created(name)
                self.log(f"[fleet] created {name}")
        ledger.save()

    def _placement(self) -> list[str] | None:
        """Nodes to pin new workers to, or ``None``. A reservation already decides placement."""
        denied = denied_nodes(self.cfg.badcards, self.log) if self.cfg.lepton.reservation is None else {}
        if not denied:
            return None
        try:
            live = self.platform.list_nodes()
        except Exception as exc:  # noqa: BLE001 -- placement is an optimisation; fail open
            self.log(f"[fleet] cannot list nodes ({exc!r}); not pinning")
            return None
        return allowed_nodes(live, denied, log=self.log)

    def _classify_failures(self) -> None:
        for name in self.ledger.unclassified_failures():
            stored = self._stored_log(name)
            if stored is not None and self._category(stored):
                self._record(name, stored)
            elif (text := self.platform.job_log(name)) is not None:
                self._record(name, text)
            elif self.ledger.log_missing(name) >= LOG_READS:
                self.log(f"[fleet] {name} failed and no log named a cause; recorded without a category")
                self.ledger.record(name, None)

    def _stored_log(self, name: str) -> str | None:
        """The store's copy, which may lack the last lines if shipping failed; final only with a category."""
        if self.pod_log is None:
            return None
        try:
            return self.pod_log(name)
        except Exception as exc:  # noqa: BLE001 -- fall back to the platform; a later poll reads the store again
            self.log(f"[fleet] cannot read {name}'s stored log ({exc!r})")
            return None

    def _category(self, text: str) -> tuple[Literal["integrity", "shared"], str] | None:
        return classify(text, integrity=self.cfg.integrity_markers, shared=self.cfg.shared_markers)

    def _record(self, name: str, text: str, *, from_log: bool = True) -> None:
        found = self._category(text)
        self.ledger.record(name, *(found or (None, "")), from_log=from_log)
