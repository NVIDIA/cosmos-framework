# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Dataloader timing instrumentation for the Lance providers.

The Lance image/video providers apply their augmentor chain in a plain Python
loop, so — unlike ``imaginaire/datasets/webdataset/webdataset.py`` — they never
stamp the per-sample timing fields (``_sample_time``, ``_aug_time``,
``_aug_step_times``) that ``joint_dataloader._aggregate_worker_timing`` folds
into ``_worker_*`` batch fields. Without those fields the ``dataloading_monitor``
callback emits no ``dl_worker_batch_time`` / ``dl_worker_balance_per_dataset`` /
``dl_worker_augmentation`` metrics for Lance runs.

:func:`iter_augmented_with_timing` reproduces the WebDataset instrumentation so
those W&B metrics appear for Lance-backed training too. The augmentor step name
matches WebDataset's ``augmentor_fn`` (``__name__`` if present, else the class
name) so the ``aug_steps/<Step>`` series line up across data backends.
"""

import time
import weakref
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

from cosmos_framework.datasets.generator.lance.progress_logging import (
    RejectionProgress,
    watch_operation,
)
from cosmos_framework.datasets.generator.lance.sample_rng import (
    LANCE_REPLAY_POSITION_KEY,
    LANCE_SAMPLE_RESUME_CURSOR_KEY,
    LANCE_SAMPLE_RNG_SEED_KEY,
    isolated_sample_rng,
)
from cosmos_framework.datasets.generator.source_positions import (
    DROP_AUGMENT,
    DROP_AUGMENT_ERROR,
    MAX_CONSECUTIVE_SAMPLE_ERRORS,
    SOURCE_POSITION_KEY,
    DropRecord,
    SourceTag,
    tag_with_drops,
)
from cosmos_framework.datasets.generator.stall_diagnostics import SampleStallWatch
from cosmos_framework.runtime.logging import log


def _augmentor_step_name(aug: Any) -> str:
    """Match the step name used by WebDataset ``Dataset.augmentor_fn``."""
    return getattr(aug, "__name__", None) or type(aug).__name__


class AugmentorSampleDropError(RuntimeError):
    """Signal a bounded, recoverable sample drop from an augmentor pipeline."""

    def __init__(self, message: str, *, drop_context: str, consecutive_drops: int) -> None:
        super().__init__(message)
        self.drop_context = drop_context
        self.consecutive_drops = consecutive_drops


@dataclass
class _Leftover:
    """What a wrapper over a source of tagged samples (``source_positions``) leaves the next wrapper over that source.

    A mixture that iterates a finite reader again wraps it anew. The new wrapper's first returned sample carries the
    rejected positions that no sample of the ended iteration was left to carry, and its counts of samples rejected or
    failed in a row continue the old ones: a source whose every sample is rejected or raises reaches
    ``max_consecutive_drops`` or ``MAX_CONSECUTIVE_SAMPLE_ERRORS`` across its passes, as an infinite source does.
    """

    drops: list[DropRecord] = field(default_factory=list)
    consecutive_drops: int = 0
    consecutive_errors: int = 0


# By source: what a wrapper left when its source ended (``_Leftover``).
_LEFTOVERS: "weakref.WeakKeyDictionary[Any, _Leftover]" = weakref.WeakKeyDictionary()


def _take_leftover(source: object) -> _Leftover | None:
    """What an earlier wrapper over ``source`` left when ``source`` ended; the caller now continues it."""
    try:
        return _LEFTOVERS.pop(source, None)
    except TypeError:  # a source that cannot be weakly referenced (a list) never has any
        return None


def _leave(source: object, leftover: _Leftover, drop_context: str) -> None:
    """Keep ``leftover`` for the next wrapper over ``source``, which ended before a sample could carry its drops."""
    try:
        held = _LEFTOVERS.setdefault(source, _Leftover())
    except TypeError:
        if leftover.drops:
            log.warning(
                f"[SourcePositions] {drop_context}: a {type(source).__name__} source ended while "
                f"{len(leftover.drops)} rejected positions waited for a sample to carry them; they stay open until a "
                "resume reads them again.",
                rank0_only=False,
            )
        return
    held.drops.extend(leftover.drops)
    held.consecutive_drops = leftover.consecutive_drops
    held.consecutive_errors = leftover.consecutive_errors


class _AugmentedWithTimingIterator:
    """Apply one timed augmentation step without retaining its returned sample.

    A generator frame keeps its local variables while it is suspended at
    ``yield``. Multi-source loaders keep one suspended iterator per source, so
    retaining ``sample`` or ``result`` there can pin every source's most recent
    decoded media tensor. ``__next__`` returns from a normal call frame instead;
    its per-sample locals are released as soon as the caller receives the item.
    """

    def __init__(
        self,
        source: Iterable[dict[str, Any] | None],
        augmentors: list[Any],
        prepare: Callable[[dict[str, Any]], dict[str, Any] | None] | None,
        max_consecutive_drops: int | None,
        drop_context: str,
        drop_error_hint: str | None,
        yield_drops: bool,
    ) -> None:
        self._source: Iterator[dict[str, Any] | None] = iter(source)
        # Keys what this wrapper takes over from an earlier wrapper, and leaves to the next one (``_Leftover``).
        self._source_owner: Iterable[dict[str, Any] | None] = source
        leftover = _take_leftover(source)
        # Whether tagged samples (``source_positions``) went through this wrapper or an earlier one over its source.
        self._source_positions: bool = leftover is not None
        if leftover is None:
            leftover = _Leftover()
        self._augmentors: list[Any] = augmentors
        self._prepare: Callable[[dict[str, Any]], dict[str, Any] | None] | None = prepare
        self._max_consecutive_drops: int | None = max_consecutive_drops
        self._drop_context: str = drop_context
        self._drop_error_hint: str | None = drop_error_hint
        self._yield_drops: bool = yield_drops
        self._consecutive_drops: int = leftover.consecutive_drops
        self._last_resume_cursor: int | None = None
        self._stall_watch: SampleStallWatch = SampleStallWatch(name=drop_context)
        self._progress_source: str = str(getattr(source, "source_name", drop_context))
        self._rejection_progress: RejectionProgress = RejectionProgress(self._progress_source)
        # Source positions of rejected samples, carried by the next returned sample (``source_positions``). They
        # start with those an earlier wrapper over the same source held when the source ended.
        self._carried_drops: list[DropRecord] = leftover.drops
        # Tagged samples in a row whose prepare hook or augmentor raised; see ``_drop_failed_sample``.
        self._consecutive_errors: int = leftover.consecutive_errors

    def __iter__(self) -> "_AugmentedWithTimingIterator":
        return self

    def close(self) -> None:
        """Forward teardown to the source generator.

        Every call site does ``yield from iter_augmented_with_timing(...)`` inside a
        generator, and ``yield from`` delegates ``close`` to the sub-iterator. Back
        when this class was itself a generator, closing the outer generator threw
        ``GeneratorExit`` into it and closed the Lance source. A plain iterator class
        has no ``close``, so that delegation silently stopped and the source's
        ``pa.memory_map`` handle was only released when GC happened to collect it --
        with one suspended iterator per stream, that defers teardown unpredictably.
        """
        close = getattr(self._source, "close", None)
        if close is not None:
            close()

    @property
    def last_resume_cursor(self) -> int | None:
        """Return the source cursor after the most recent raw sample attempt."""
        return self._last_resume_cursor

    def _record_drop(self, *, source: str) -> None:
        self._consecutive_drops += 1
        if self._max_consecutive_drops is not None and self._consecutive_drops >= self._max_consecutive_drops:
            message = f"{self._drop_context} dropped {self._consecutive_drops} consecutive samples; {source}."
            if self._drop_error_hint is not None:
                message = f"{message} {self._drop_error_hint}"
            raise AugmentorSampleDropError(
                message,
                drop_context=self._drop_context,
                consecutive_drops=self._consecutive_drops,
            )

    def _carry_drops(self, position_tag: str | None, reason: str) -> None:
        """Hold a rejected or failed sample's positions, its own under ``reason``, for the next returned sample."""
        if position_tag is not None:
            self._carried_drops.extend(SourceTag.decode(position_tag).as_drops(reason))

    def _drop_failed_sample(self, step: str, sample_id: str, error: Exception) -> None:
        """Drop a sample with a source position whose ``step`` raised, with a warning, instead of failing the worker.

        A resumed pass reads its open rows again, so a row that always fails would stop every resume. The sample's
        position is carried as a ``DROP_AUGMENT_ERROR`` drop, which the source-positions callback reports and limits to
        a share of its entry's positions; a source whose samples raise this many times in a row raises.
        """
        self._consecutive_errors += 1
        if self._consecutive_errors >= MAX_CONSECUTIVE_SAMPLE_ERRORS:
            raise RuntimeError(
                f"{self._drop_context}: the last {self._consecutive_errors} samples raised in {step}."
            ) from error
        log.warning(
            f"[SourcePositions] {self._drop_context}: dropping sample {sample_id!r}, whose {step} raised: {error!r}",
            rank0_only=False,
        )

    def take_carried_drops(self) -> str | None:
        """The positions held since the last returned sample, as a tag of drops alone, which the caller now carries.

        With ``yield_drops`` a caller that turns the yielded ``None`` into a drop marker puts this tag on the marker,
        so the rejected positions are committed with the marker instead of waiting for the next accepted sample.
        """
        if not self._carried_drops:
            return None
        tag = tag_with_drops(None, self._carried_drops)
        self._carried_drops = []
        return tag

    def __next__(self) -> dict[str, Any] | None:
        while True:
            # A worker stuck on one raw sample dumps its own stacks (a Python watchdog thread, see stall_diagnostics) and names the sample once done.
            with self._stall_watch as watch:
                t_start = time.monotonic()
                with watch_operation("fetch_sample", source=self._progress_source):
                    try:
                        sample = next(self._source)
                    except StopIteration:
                        if self._source_positions:
                            # No sample of this iteration is left to carry the held drops: the next wrapper over the
                            # source carries them, and continues the counts of samples rejected or failed in a row.
                            _leave(
                                self._source_owner,
                                _Leftover(self._carried_drops, self._consecutive_drops, self._consecutive_errors),
                                self._drop_context,
                            )
                            self._carried_drops = []
                        raise
                if sample is None:
                    self._last_resume_cursor = None
                    self._rejection_progress.record("source", time.monotonic() - t_start, "")
                    self._record_drop(source="source yielded None")
                    if self._yield_drops:
                        return None
                    continue
                resume_cursor = sample.get(LANCE_SAMPLE_RESUME_CURSOR_KEY)
                if resume_cursor is not None and not isinstance(resume_cursor, int):
                    raise TypeError(
                        f"{LANCE_SAMPLE_RESUME_CURSOR_KEY} must be an int, got {type(resume_cursor).__name__}."
                    )
                self._last_resume_cursor = resume_cursor
                # Taken off before the hooks, which may rebuild the dict, and put back on the returned sample.
                position_tag = sample.pop(SOURCE_POSITION_KEY, None)
                if position_tag is not None:
                    self._source_positions = True

                sample_id = str(sample.get("__key__", ""))
                watch.note(key=sample_id, step="prepare")
                sample_url = str(sample.get("__url__", ""))
                # A rejection (None) is an augment drop; an exception, an error drop.
                drop_reason = DROP_AUGMENT
                try:
                    with watch_operation("prepare", source=self._progress_source, sample_id=sample_id, url=sample_url):
                        result = self._prepare(sample) if self._prepare is not None else sample
                except Exception as error:
                    if position_tag is None:
                        raise
                    self._drop_failed_sample("prepare", sample_id, error)
                    drop_reason = DROP_AUGMENT_ERROR
                    result = None
                if result is None:
                    self._carry_drops(position_tag, drop_reason)
                    self._rejection_progress.record("prepare", time.monotonic() - t_start, sample_id)
                    self._record_drop(source="prepare hook returned None")
                    if self._yield_drops:
                        return None
                    continue

                sample_seed = result.pop(LANCE_SAMPLE_RNG_SEED_KEY, None)
                result.pop(LANCE_SAMPLE_RESUME_CURSOR_KEY, None)
                # The row's replay position (``replay_resume``) is metadata, not augmentor input: it rides past the chain,
                # whose steps may rebuild the sample dict, onto the augmented sample.
                replay_position = result.pop(LANCE_REPLAY_POSITION_KEY, None)
                if sample_seed is not None and not isinstance(sample_seed, int):
                    raise TypeError(f"{LANCE_SAMPLE_RNG_SEED_KEY} must be an int, got {type(sample_seed).__name__}.")

                aug_start = time.monotonic()
                aug_step_times: dict[str, float] = {}
                watch.step_times = aug_step_times
                rng_context = isolated_sample_rng(sample_seed) if sample_seed is not None else nullcontext()
                with rng_context:
                    for aug in self._augmentors:
                        if result is None:
                            break
                        step_start = time.monotonic()
                        step_name = _augmentor_step_name(aug)
                        watch.note(step=step_name)
                        try:
                            with watch_operation(
                                step_name, source=self._progress_source, sample_id=sample_id, url=sample_url
                            ):
                                result = aug(result)
                        except Exception as error:
                            if position_tag is None:
                                raise
                            self._drop_failed_sample(step_name, sample_id, error)
                            drop_reason = DROP_AUGMENT_ERROR
                            result = None
                        aug_step_times[step_name] = time.monotonic() - step_start
                        if result is None:
                            self._rejection_progress.record(step_name, time.monotonic() - t_start, sample_id)
                if result is None:
                    self._carry_drops(position_tag, drop_reason)
                    self._record_drop(source=f"augmentor {_augmentor_step_name(aug)!r} returned None")
                    if self._yield_drops:
                        return None
                    continue

                self._consecutive_drops = 0
                self._consecutive_errors = 0
                self._rejection_progress.record(None, 0.0, sample_id)
                if self._carried_drops:
                    position_tag = tag_with_drops(position_tag, self._carried_drops)
                    self._carried_drops = []
                if position_tag is not None:
                    result[SOURCE_POSITION_KEY] = position_tag
                if replay_position is not None:
                    result[LANCE_REPLAY_POSITION_KEY] = replay_position
                result["_aug_step_times"] = aug_step_times
                result["_aug_time"] = time.monotonic() - aug_start
                if "__url__" in result:
                    result["__url__"] = str(result["__url__"])
                result["_sample_time"] = time.monotonic() - t_start
                return result


def iter_augmented_with_timing(
    source: Iterable[dict[str, Any] | None],
    augmentors: list[Any],
    prepare: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    max_consecutive_drops: int | None = None,
    drop_context: str = "Lance augmentor pipeline",
    drop_error_hint: str | None = None,
    yield_drops: bool = False,
) -> _AugmentedWithTimingIterator:
    """Apply ``augmentors`` to each ``source`` sample, stamping timing fields.

    Mirrors the instrumentation in ``imaginaire/datasets/webdataset/webdataset.py``
    (``_sample_timer`` + ``augmentor_fn``):

    - ``_sample_time``: wall-clock to produce one sample (source fetch + prepare
      + full augmentation), matching the WebDataset pipeline's last-stage timer.
    - ``_aug_time``: total time spent inside the augmentor chain.
    - ``_aug_step_times``: ``{step_name: seconds}`` per augmentor.

    Args:
        source: Upstream iterable yielding raw sample dicts (Lance I/O + decode),
            or None for a dropped source occurrence.
        augmentors: Instantiated augmentor callables, applied in order. Any one
            returning ``None`` drops the sample (no value is yielded).
        prepare: Optional per-sample hook run before augmentation (e.g. caption
            injection or video decode). Returning ``None`` drops the sample.
        max_consecutive_drops: Raise after this many consecutive prepare or
            augmentation drops. ``None`` preserves the unbounded default used
            by existing image/video providers.
        drop_context: Source label included in the bounded-drop error.
        drop_error_hint: Optional caller-specific troubleshooting guidance.
        yield_drops: Yield ``None`` for a dropped sample instead of retrying the
            same source internally. The VLM mixer uses this to redraw a source.

    Yields:
        Augmented sample dicts with the timing fields above attached.
    """
    if max_consecutive_drops is not None and max_consecutive_drops < 1:
        raise ValueError(f"max_consecutive_drops must be positive, got {max_consecutive_drops}.")
    return _AugmentedWithTimingIterator(
        source=source,
        augmentors=augmentors,
        prepare=prepare,
        max_consecutive_drops=max_consecutive_drops,
        drop_context=drop_context,
        drop_error_hint=drop_error_hint,
        yield_drops=yield_drops,
    )
