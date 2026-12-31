# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Step-scoped MOPD scoring for single-turn responses and admitted Harbor episodes.

Independent vLLM groups score disjoint routed batches concurrently. The data plane checks every
lane and restores source order from the leaders' results. Only counts and reports reach the driver;
the result is committed after each teacher's report agrees across its lanes. The synchronous
runner uses one streaming step even for a single independent teacher. Whole-batch callers retain
the direct leader path. A partitioned teacher's lanes each return a share, which the next consumer
concatenates.

Teachers on the student's cards (``shared_devices``) take them in turn after the loop has put the
rollout engine to sleep: each is moved on, scores, and is moved off before the next one moves on.
The release is submitted behind the score on the same actors, so it runs whether or not the score
failed; the round then checks that every teacher is off the cards before the policy takes them.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from cosmos_framework.posttrain.algorithm.mopd.routing import TeacherRouter
from cosmos_framework.posttrain.utils.entry import resolve_all, resolve_identical
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle, release_result_handles

if TYPE_CHECKING:
    from cosmos_framework.posttrain.workers.teacher_dispatcher import TeacherDispatcher
    from cosmos_framework.posttrain.workers.teacher_pipeline import TeacherStep


class TeacherPool:
    """Driver-side ``teacher`` unit over ``(teacher_id, WorkerGroup)`` pairs, in declaration order.

    Args:
        teachers: The teacher WorkerGroups by id, in declaration order.
        partitioned: Each lane returns its own share (FSDP) instead of the leader returning the batch.
        shared_devices: The teachers live on the rollout's and policy's cards and score in turns.
        router: The same routing rule as the bodies, required to split independent teachers' inputs.
    """

    def __init__(
        self,
        teachers: Sequence[tuple[str, Any]],
        *,
        partitioned: bool,
        shared_devices: bool,
        router: TeacherRouter | None = None,
    ) -> None:
        if not teachers:
            raise ValueError("TeacherPool needs at least one teacher")
        ids = [teacher_id for teacher_id, _ in teachers]
        if len(set(ids)) != len(ids):
            raise ValueError(f"teacher ids must be unique, got {ids}")
        independent = len(ids) > 1 and not partitioned and not shared_devices
        if independent and router is None:
            raise ValueError("independent teachers require a routing rule")
        self._router = None if partitioned or shared_devices else router or TeacherRouter("fixed", ids[0])
        self._active = False
        self._stream_report = False
        self._last_batch_stats: dict[str, float | int] | None = None
        self._teachers = tuple(teachers)
        self._dispatcher: TeacherDispatcher | None = None
        self.partitioned = partitioned
        # Read by `grpo.loop`: the engine must release the cards before the first teacher's turn.
        self.shares_rollout_devices = shared_devices

    @property
    def supports_overlap(self) -> bool:
        return self._router is not None

    @contextmanager
    def dispatching(self) -> Iterator[None]:
        """Share physical scoring lanes during a bounded-async run only."""
        from cosmos_framework.posttrain.workers.teacher_dispatcher import TeacherDispatcher

        if not self.supports_overlap or self._active or self._dispatcher is not None:
            raise RuntimeError("async scoring requires an idle independent teacher pool")
        dispatcher = self._dispatcher = TeacherDispatcher(self._teachers)
        try:
            yield
        finally:
            self._dispatcher = None
            dispatcher.close()

    def step(self, version: int, *, capacity: int, allow_discard: bool = False) -> TeacherStep:
        """One logical batch. In async mode version names its intended training update."""
        if self._router is None or self._active:
            raise RuntimeError("an idle independent teacher pool is required for streaming scores")
        if type(capacity) is not int or capacity < 1 or type(version) is not int or version < 0:
            raise ValueError("teacher step requires a positive collection budget and a nonnegative version")
        from cosmos_framework.posttrain.workers.teacher_pipeline import TeacherStep

        self._last_batch_stats = None
        self._stream_report = True
        step = TeacherStep(
            self._teachers,
            self._router,
            version,
            capacity=capacity,
            allow_discard=allow_discard,
            publish=self._complete if self._dispatcher is None else None,
            dispatcher=self._dispatcher,
        )
        self._active = self._dispatcher is None
        return step

    def _complete(self, reports: dict[str, dict[str, float | int]] | None) -> None:
        self._last_batch_stats = self._metrics(reports) if reports is not None else None
        self._active = False

    def score(self, scored: Any) -> Any:
        """Return one scored batch; a failed parallel turn never exposes a partial result."""
        if self._active or self._dispatcher is not None:
            raise RuntimeError("cannot start whole-batch scoring during a streaming teacher step")
        self._stream_report = False
        if self._router is not None and len(self._teachers) > 1:
            from cosmos_framework.posttrain.workers.teacher_scoring import routed_teacher_scores

            self._last_batch_stats = None
            with routed_teacher_scores(scored, self._teachers, self._router) as (batch, counts):
                self._last_batch_stats = self._read_stats(counts)
                return batch

        handle = scored
        for teacher_id, group in self._teachers:
            try:
                if self.shares_rollout_devices:
                    resolve_all(group.onload())
                result = group.score(handle)
            finally:
                # Queue release behind every submitted score, even if submission failed on a later lane.
                if handle is not scored:
                    release_result_handles(handle)
                if self.shares_rollout_devices:
                    resolve_all(group.offload())
            if self.shares_rollout_devices and not all(resolve_all(group.offloaded())):
                raise RuntimeError(f"teachers {[teacher_id]} still hold the shared cards after scoring")
            if not self.partitioned and isinstance(result, CollectiveHandle) and int(result.shape[1]) > 1:
                handle = result.replica_leads()
                result.release()
            else:
                handle = result
        return handle

    def require_offloaded(self) -> None:
        """No shared teacher may remain on the cards when the student service starts."""
        if self.shares_rollout_devices:
            resident = [tid for tid, group in self._teachers if not all(resolve_all(group.offloaded()))]
            if resident:
                raise RuntimeError(f"teachers {resident} still hold the shared cards before serving starts")

    def step_stats(self, step: TeacherStep) -> dict[str, float | int]:
        """Consume just this async batch's reports, even when later batches finished first."""
        return self._metrics(step.take_reports())

    def batch_stats(self) -> dict[str, float | int]:
        """Consume every teacher's report, keyed ``train/mopd_teacher/<id>/<metric>``."""
        if not self._stream_report and (self._router is None or len(self._teachers) == 1):
            return self._read_stats()
        if self._last_batch_stats is None:
            raise RuntimeError("no completed parallel teacher report; score must succeed first")
        stats, self._last_batch_stats = self._last_batch_stats, None
        return stats

    def _read_stats(self, counts: dict[str, tuple[int, int]] | None = None) -> dict[str, float | int]:
        reports = {}
        for teacher_id, group in self._teachers:
            handle = group.batch_stats()
            try:
                report = resolve_identical(handle, operation=f"teacher {teacher_id!r} batch_stats")
            finally:
                release_result_handles(handle)
            if counts is not None:
                reported = (report["train/mopd_teacher_rows"], report.get("train/opd_teacher_scored_sequences", 0))
                if reported != counts[teacher_id]:
                    raise RuntimeError(
                        f"teacher {teacher_id!r} reported {reported} rows but returned {counts[teacher_id]}"
                    )
            reports[teacher_id] = report
        return self._metrics(reports)

    @staticmethod
    def _metrics(reports: dict[str, dict[str, float | int]]) -> dict[str, float | int]:
        return {
            f"train/mopd_teacher/{teacher_id}/{key.removeprefix('train/')}": value
            for teacher_id, report in reports.items()
            for key, value in report.items()
        }

    def connection_registry(self) -> dict:
        """The teachers' data-plane store owners, for the loop's pool-lease barrier."""
        owners: dict = {}
        for _teacher_id, group in self._teachers:
            owners.update(group.connection_registry())
        return owners
