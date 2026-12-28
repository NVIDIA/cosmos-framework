# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Sequence-length buckets for a mixed-source packer.

A packer that mixes sources inside each batch lets one rank draw a few very long
samples while its peers draw many short ones. Their projected costs can match while
their real step times do not, so the step waits for the slowest rank. Length
buckets build every payload of one training step from a single bucket instead:
samples below ``crossover_tokens`` packed tokens are *short*, the rest *long*.

Routing is by length only: whichever source a sample comes from, its packed token
count decides its bucket. Each bucket has one FIFO queue over all sources. Fresh
samples are drawn only by short payloads, with the usual source probabilities: a
short payload packs its bucket's queue first, then draws, and a fresh long sample
joins the long queue (spilled to the rank's SSD cache when one is configured). A
long payload packs only from the long queue, and a step builds long payloads only
once the long queue of every rank building that step holds more than one long
payload can take (its queued samples exceed the long token ceiling, time target or
sample cap), so long payloads are full. No sample is dropped for its length, and
since every fresh draw follows the source probabilities, each source keeps its
share of the drawn tokens.

A rank whose queue fills first waits for its peers and keeps routing long draws into
its queue meanwhile. Replicas draw different samples, so without a bound the queue of
a rank that draws more long samples than its slowest peer would keep growing. The
long-queue cap bounds it: once a rank's queued long tokens exceed
``long_queue_cap_payloads`` times the long token ceiling, every rank building that
step builds a long payload on the next step. A rank whose queue cannot fill the
payload tops it up under the long token and time limits: its queued long samples
first, then its queued short ones, then fresh draws of any length, so repeated top-ups
drain its short queue rather than grow it, and the over-cap rank
drains a full payload from its queue. While it stays over the cap, each step drains
another payload, so its queue stays within about ``long_queue_cap_payloads`` payloads
plus the long draws of one short payload.

Every rank building the same step must agree on its bucket. Under a
``HybridJointDataLoader``, the replica ranks sharing a CP slot build the same
payloads; each reports whether its long queue is ready in its slot's row of the
hybrid's per-fetch collective (:class:`LongQueueReadiness`), and the slot goes long
when all of them are ready or any of them is over the cap. A loader without an owning hybrid decides from its own
queue.

Queued samples are not checkpointed. They are lost on restart, as the packer's
deferred candidates already are.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass

import numpy as np

SHORT_BUCKET: int = 0
LONG_BUCKET: int = 1
BUCKET_NAMES: tuple[str, str] = ("short", "long")


@dataclass
class LengthBucketConfig:
    """Split a mixed packer's payloads into short and long sequence-length buckets.

    Attributes:
        crossover_tokens: Packed tokens (the packer's admission count: all modalities,
            caption included) at or above which a sample is long.
        short_max_sequence_length: Token ceiling of short payloads. ``None`` keeps the
            packer's ``max_sequence_length``.
        long_max_sequence_length: Token ceiling of long payloads. ``None`` keeps the
            packer's ``max_sequence_length``.
        short_iteration_time_target: Projected-time target of short payloads, in
            seconds. ``None`` keeps the packer's ``iteration_time_budget`` target.
            Requires the packer to have a time budget, whose cost model it reuses.
        long_iteration_time_target: The same for long payloads.
        tail_miss_limit: A short payload's draws after its first deferral stay on the
            full source distribution: a short sample of an excluded source is held for a
            later short payload instead of being replaced by another source's draw, and the
            payload closes once its deferred and held candidates reach this many (default
            4). Every source is then drawn at its controlled probability; held samples
            rejoin the front of the short queue. Without the limit, later draws would
            renormalize over the sources still eligible, shifting each payload's last draws
            toward the sources rarely excluded (those whose samples mostly route to the
            other bucket): in a replay of the v2 video row's real samples that left the mix
            19% off target (total variation) against 1.6% with the limit. Renormalizing
            could also keep drawing only long samples once the short sources were excluded,
            so the limit is required.
        long_queue_cap_payloads: Cap on a rank's queued long tokens, in multiples of the
            long token ceiling (the default, 3). A rank over it makes every rank building
            the same step build a long payload, topping up from fresh draws when its queue
            cannot fill it, so each rank's long queue stays bounded however its draws are
            skewed. ``None`` disables the cap. It has no effect when long payloads have no
            token ceiling.
    """

    crossover_tokens: int = 150_000
    short_max_sequence_length: int | None = None
    long_max_sequence_length: int | None = None
    short_iteration_time_target: float | None = None
    long_iteration_time_target: float | None = None
    tail_miss_limit: int = 4
    long_queue_cap_payloads: float | None = 3.0

    def __post_init__(self) -> None:
        if self.crossover_tokens < 1:
            raise ValueError(f"crossover_tokens must be positive, got {self.crossover_tokens}.")
        for name in ("short_max_sequence_length", "long_max_sequence_length"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be positive, got {value}.")
        for name in ("short_iteration_time_target", "long_iteration_time_target"):
            value = getattr(self, name)
            if value is not None and not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, got {value}.")
        # An integer, not just a number at least 1: Hydra parses an override such as ``inf`` or
        # ``nan`` as a float, and the tail's ``len(held) >= miss_limit`` check would never close.
        if (
            isinstance(self.tail_miss_limit, bool)
            or not isinstance(self.tail_miss_limit, numbers.Integral)
            or self.tail_miss_limit < 1
        ):
            raise ValueError(f"tail_miss_limit must be a positive integer, got {self.tail_miss_limit!r}.")
        if self.long_queue_cap_payloads is not None and not (
            np.isfinite(self.long_queue_cap_payloads) and self.long_queue_cap_payloads >= 1
        ):
            # Below one payload the cap would fire before the queue can fill a payload, and long
            # payloads would be topped up even when every replica's queue was about to be ready.
            raise ValueError(f"long_queue_cap_payloads must be at least 1, got {self.long_queue_cap_payloads}.")

    def bucket_of(self, num_tokens: int) -> int:
        """Bucket index of a sample with ``num_tokens`` packed tokens."""
        return LONG_BUCKET if num_tokens >= self.crossover_tokens else SHORT_BUCKET


class LongQueueReadiness:
    """Which CP slots go long on the next payload, as synchronized observation rows.

    Row ``k`` counts the ranks of CP slot ``k`` (one per replica group, all building the same
    payloads) whose long queue is ready, and row ``num_slots + k`` those whose long queue is over
    its cap. Each such rank records ``1`` in its slot's rows before every collective of the owning
    hybrid; the all-reduce sums them. The slot goes long when every replica is ready or any is over
    the cap. The rows match ``_SynchronizedTokenMix``'s ``(tokens, count)`` layout, and an
    observation replaces the row's state rather than adding to it, so a rank that drained its
    queue lowers the count on the next fetch.

    Attributes:
        names: Observation row names: the ready rows, then the over-cap rows, one per CP slot.
        num_slots: CP slots.
        num_replicas: Ranks per CP slot.
        ready_counts: Ready ranks per CP slot at the last collective.
        over_cap_counts: Over-cap ranks per CP slot at the last collective.
    """

    def __init__(self, num_slots: int, num_replicas: int) -> None:
        if num_slots < 1 or num_replicas < 1:
            raise ValueError(f"num_slots and num_replicas must be positive, got {num_slots} and {num_replicas}.")
        self.names: list[str] = [f"long_ready_slot_{slot}" for slot in range(num_slots)] + [
            f"long_over_cap_slot_{slot}" for slot in range(num_slots)
        ]
        self.num_slots: int = num_slots
        self.num_replicas: int = num_replicas
        self.ready_counts: np.ndarray = np.zeros(num_slots, dtype=np.int64)
        self.over_cap_counts: np.ndarray = np.zeros(num_slots, dtype=np.int64)

    def observe(self, index: int, tokens: int, *, batch_count: int = 1) -> None:
        """Set row ``index``'s rank count from its rank-summed row; ``batch_count`` is unused."""
        del batch_count
        if index < self.num_slots:
            self.ready_counts[index] = tokens
        else:
            self.over_cap_counts[index - self.num_slots] = tokens

    def all_ready(self, slot: int) -> bool:
        """Whether every replica rank of CP slot ``slot`` reported a ready long queue."""
        return bool(self.ready_counts[slot] >= self.num_replicas)

    def any_over_cap(self, slot: int) -> bool:
        """Whether any replica rank of CP slot ``slot`` reported a long queue over its cap."""
        return bool(self.over_cap_counts[slot] > 0)
