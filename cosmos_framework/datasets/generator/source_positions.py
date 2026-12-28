# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exact-once-per-pass source positions, so a resumed run continues every source where it stopped.

An *entry* is one leaf dataset of a training loader tree, named by its path in the tree. A *slot* is
one (rank, DataLoader worker) pair of the stream that reads the entry. A slot owns a fixed slice of
the entry's rows and reads it in passes, in any order. An entry with fewer than ``MIN_SLOT_ROWS`` rows per
slot is read as copies (``copied_slot_positions``): its rows repeated, each the same number of times, until
every slot's slice holds that many different rows, or all of them.

Every sample carries a tag (``SOURCE_POSITION_KEY``) with its entry, slot, pass and offset in the
slice, and the positions its reader dropped since its previous sample (failed reads, rejected rows).
Joint loaders list the tags of trained samples and of discarded ones on the batch
(``TRAINED_POSITIONS_KEY``, ``DROPPED_POSITIONS_KEY``). A trainer callback marks them done in a
per-rank ``SourcePositionLedger`` once the step that trains the batch has run, and checkpoints it.

On resume the loader gives each reader its entry's saved slot states; each slot reopens its oldest
open pass and skips the positions already done. So after a slot completes ``n`` passes, every row of
its slice has been trained exactly ``n`` times, less the logged drops (every copy, for an entry read as
copies). The order, the batch makeup, the mixing draws and the augmentation draws after a resume
differ from an uninterrupted run.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

import numpy as np

from cosmos_framework.runtime.logging import log

SOURCE_POSITION_KEY = "_src_pos"
TRAINED_POSITIONS_KEY = "_src_pos_trained"
DROPPED_POSITIONS_KEY = "_src_pos_dropped"
LEDGER_FORMAT = "source_positions/v1"

# Drop reasons recorded with a dropped position.
DROP_TAKE = "take"
DROP_BUILD = "build"
DROP_AUGMENT = "augment"
DROP_PACKER = "packer"
# Errors rather than rejections: a row whose build raised (other than a rejection error its reader declares), and a
# sample whose prepare hook or augmentor raised. The callback fails a run once they pass a share of an entry's
# committed positions.
DROP_BUILD_ERROR = "build_error"
DROP_AUGMENT_ERROR = "augment_error"
ERROR_DROP_REASONS: frozenset[str] = frozenset({DROP_BUILD_ERROR, DROP_AUGMENT_ERROR})

_DEFAULT_TAKE_ATTEMPTS = 3
_DEFAULT_TAKE_RETRY_DELAY_S = 2.0
# Consecutive passes that produce no sample before a reader gives up, so a slot whose rows are all
# rejected neither spins forever nor accumulates drop records with no sample to carry them.
_MAX_EMPTY_PASSES = 2
# The fewest different rows a slot reads of an entry: as many as the readers' amplification gives each worker without
# source positions (``_MIN_ROWS_PER_PARTITION``). With fewer, a slot whose few rows always fail their build would stop
# its reader (``_MAX_EMPTY_PASSES``), and one whose few rows an augmentor always rejects would keep it spinning.
MIN_SLOT_ROWS = 32
# A row whose build raises is dropped with a warning: a resumed pass reads its open rows again, so a row that always
# fails would otherwise stop every resume. By default, a reader whose builds raise this many times in a row raises.
MAX_CONSECUTIVE_SAMPLE_ERRORS = 64


class SourcePositionError(RuntimeError):
    """A saved position ledger cannot be applied to the current data, topology or record."""


@dataclass(frozen=True)
class PositionRecord:
    """One row, or one part of a row that yields several samples, in one pass of a slot."""

    entry: str
    slot: int
    pass_index: int
    offset: int
    pass_length: int
    signature: str
    part: int = 0
    parts: int = 1

    def encode(self) -> list[Any]:
        return [
            self.entry,
            self.slot,
            self.pass_index,
            self.offset,
            self.pass_length,
            self.signature,
            self.part,
            self.parts,
        ]

    @classmethod
    def decode(cls, values: list[Any]) -> PositionRecord:
        entry, slot, pass_index, offset, pass_length, signature, part, parts = values
        return cls(
            entry=str(entry),
            slot=int(slot),
            pass_index=int(pass_index),
            offset=int(offset),
            pass_length=int(pass_length),
            signature=str(signature),
            part=int(part),
            parts=int(parts),
        )


# A dropped position and the reason it was dropped.
DropRecord = tuple[PositionRecord, str]


@dataclass(frozen=True)
class SourceTag:
    """The positions one sample accounts for: its own, and the drops it carries."""

    own: PositionRecord | None
    drops: tuple[DropRecord, ...] = ()

    def encode(self) -> str:
        own = None if self.own is None else self.own.encode()
        drops = [[*record.encode(), reason] for record, reason in self.drops]
        return json.dumps([own, drops], separators=(",", ":"))

    @classmethod
    def decode(cls, tag: str) -> SourceTag:
        own, drops = json.loads(tag)
        return cls(
            own=None if own is None else PositionRecord.decode(own),
            drops=tuple((PositionRecord.decode(values[:-1]), str(values[-1])) for values in drops),
        )

    def as_drops(self, reason: str) -> list[DropRecord]:
        """Every position of this tag as a drop: its own under ``reason``, then the drops it carried."""
        own: list[DropRecord] = [] if self.own is None else [(self.own, reason)]
        return [*own, *self.drops]


def tag_with_drops(tag: str | None, drops: list[DropRecord]) -> str:
    """Add carried drop records to a sample's tag, or make a tag of drops alone when it has none."""
    base = SourceTag(own=None) if tag is None else SourceTag.decode(tag)
    return SourceTag(own=base.own, drops=(*base.drops, *drops)).encode()


def slot_signature(row_ids: np.ndarray, total_slots: int, source: str = "") -> str:
    """Digest of a slot's row ids, slot count and source: a changed row set, filter, topology or table changes it.

    ``source`` names the tables the row ids point into, since tables of the same layout share their row ids.
    """
    digest = hashlib.blake2b(digest_size=8)
    digest.update(np.int64(total_slots).tobytes())
    if source:
        encoded = source.encode()
        digest.update(np.int64(len(encoded)).tobytes())
        digest.update(encoded)
    digest.update(np.ascontiguousarray(row_ids, dtype="<u8").tobytes())
    return digest.hexdigest()


def slot_copies(num_rows: int, total_slots: int) -> int:
    """How many copies of each row an entry of ``num_rows`` rows divides among ``total_slots`` slots.

    One when every slot gets at least ``MIN_SLOT_ROWS`` rows. Otherwise the fewest copies that give every slot
    ``min(MIN_SLOT_ROWS, num_rows)`` rows: at most ``total_slots``, with which every slot reads every row, so a slot's
    slice of the copies never holds more than ``num_rows`` rows, nor one row twice.
    """
    if num_rows < 1 or total_slots < 1:
        raise ValueError(f"num_rows and total_slots must be positive, got {num_rows} and {total_slots}.")
    target = min(MIN_SLOT_ROWS, num_rows)
    if num_rows >= target * total_slots:
        return 1
    return -(-target * total_slots // num_rows)


def copied_slot_positions(num_rows: int, slot: int, total_slots: int) -> np.ndarray:
    """The rows, as positions in ``[0, num_rows)``, that ``slot`` reads of an entry read as copies (``slot_copies``).

    The entry's rows are laid out ``slot_copies`` times over, in order, and the copies divided among the slots in
    balanced contiguous slices, as the rows of a larger entry are. Every slot reads at least
    ``min(MIN_SLOT_ROWS, num_rows)`` different rows and every row has the same number of copies, so once every slot has
    completed ``n`` passes, each row has been trained ``n * slot_copies`` times, less the logged drops. (Without source
    positions, readers amplify such an entry: each worker reads overlapping runs of as many rows, with no fixed count
    per row.)
    """
    copies = slot_copies(num_rows, total_slots)
    if copies == 1:
        raise ValueError(f"An entry of {num_rows} rows over {total_slots} slots is read without copies.")
    if not 0 <= slot < total_slots:
        raise ValueError(f"slot must satisfy 0 <= slot < total_slots, got slot={slot}, total_slots={total_slots}.")
    rows_per_slot, remainder = divmod(num_rows * copies, total_slots)
    start = slot * rows_per_slot + min(slot, remainder)
    stop = start + rows_per_slot + (1 if slot < remainder else 0)
    return np.arange(start, stop, dtype=np.int64) % num_rows  # [slot_rows]


class SlotLedger:
    """The done positions of one slot: the number of completed passes, then a bitmap per open pass.

    A position is done once it is trained or dropped. A pass closes when all of its positions are
    done and every earlier pass is closed. There is usually one open pass, two at a pass boundary.
    A row that yields several samples is done once all of its parts are.
    """

    def __init__(self, pass_length: int, signature: str) -> None:
        if pass_length < 1:
            raise ValueError(f"pass_length must be positive, got {pass_length}.")
        self.pass_length: int = pass_length
        self.signature: str = signature
        self.passes_done: int = 0
        self.open_passes: dict[int, np.ndarray] = {}
        self.open_counts: dict[int, int] = {}
        self.partial_parts: dict[tuple[int, int], set[int]] = {}
        self.trained: int = 0
        self.dropped: int = 0

    def matches(self, record: PositionRecord) -> bool:
        return record.pass_length == self.pass_length and record.signature == self.signature

    def is_done(self, pass_index: int, offset: int) -> bool:
        if pass_index < self.passes_done:
            return True
        bitmap = self.open_passes.get(pass_index)
        return bitmap is not None and bool(bitmap[offset])

    def done_mask(self, pass_index: int, start: int, stop: int) -> np.ndarray | None:
        """Done flags of offsets ``[start, stop)``, or None when nothing of that pass is done."""
        if pass_index < self.passes_done:
            return np.ones(stop - start, dtype=bool)
        bitmap = self.open_passes.get(pass_index)
        return None if bitmap is None else bitmap[start:stop]

    def done_parts(self, pass_index: int, offset: int) -> frozenset[int]:
        """The parts already done of a row that is not yet done."""
        return frozenset(self.partial_parts.get((pass_index, offset), ()))

    def mark(self, record: PositionRecord, *, trained: bool) -> bool:
        """Mark one position done; returns False when it already was (a duplicate commit)."""
        if not self.matches(record):
            raise SourcePositionError(
                f"Position of entry {record.entry!r} slot {record.slot} has pass length {record.pass_length} and "
                f"signature {record.signature}, but the ledger has {self.pass_length} and {self.signature}."
            )
        if record.pass_index < 0 or not 0 <= record.offset < self.pass_length or not 0 <= record.part < record.parts:
            raise SourcePositionError(f"Invalid position record {record}.")
        if self.is_done(record.pass_index, record.offset):
            return False
        key = (record.pass_index, record.offset)
        if record.parts > 1:
            parts = self.partial_parts.setdefault(key, set())
            if record.part in parts:
                return False
            parts.add(record.part)
            self._count(trained)
            if len(parts) < record.parts:
                return True
            del self.partial_parts[key]
        else:
            self._count(trained)
            # A whole-row record (a failed take or build of a row that yields several samples) also completes the
            # parts of it committed before.
            self.partial_parts.pop(key, None)
        bitmap = self.open_passes.get(record.pass_index)
        if bitmap is None:
            bitmap = np.zeros(self.pass_length, dtype=bool)
            self.open_passes[record.pass_index] = bitmap
            self.open_counts[record.pass_index] = 0
        bitmap[record.offset] = True
        self.open_counts[record.pass_index] += 1
        while self.open_counts.get(self.passes_done) == self.pass_length:
            del self.open_passes[self.passes_done]
            del self.open_counts[self.passes_done]
            self.passes_done += 1
        return True

    @property
    def open_pass_count(self) -> int:
        """Passes with done positions that are not closed, counting those that so far hold only parts of rows."""
        return len(set(self.open_passes) | {pass_index for pass_index, _ in self.partial_parts})

    def _count(self, trained: bool) -> None:
        if trained:
            self.trained += 1
        else:
            self.dropped += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "pass_length": self.pass_length,
            "signature": self.signature,
            "passes_done": self.passes_done,
            "open_passes": {
                pass_index: np.packbits(bitmap).tobytes() for pass_index, bitmap in self.open_passes.items()
            },
            "partial_parts": [
                [pass_index, offset, sorted(parts)] for (pass_index, offset), parts in self.partial_parts.items()
            ],
            "trained": self.trained,
            "dropped": self.dropped,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> SlotLedger:
        ledger = cls(int(state["pass_length"]), str(state["signature"]))
        ledger.passes_done = int(state["passes_done"])
        for pass_index, packed in state["open_passes"].items():
            bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=ledger.pass_length)
            bitmap = bits.astype(bool)
            ledger.open_passes[int(pass_index)] = bitmap
            ledger.open_counts[int(pass_index)] = int(bitmap.sum())
        for pass_index, offset, parts in state["partial_parts"]:
            ledger.partial_parts[(int(pass_index), int(offset))] = {int(part) for part in parts}
        ledger.trained = int(state.get("trained", 0))
        ledger.dropped = int(state.get("dropped", 0))
        return ledger


@dataclass
class CommitCounts:
    """What one commit did: positions trained, dropped (by reason) and already done.

    By entry, it also counts the positions it marked done and those of them dropped for an error
    (``ERROR_DROP_REASONS``).
    """

    trained: int = 0
    dropped: int = 0
    duplicates: int = 0
    drop_reasons: dict[str, int] = field(default_factory=dict)
    entry_positions: dict[str, int] = field(default_factory=dict)
    entry_errors: dict[str, int] = field(default_factory=dict)

    def add(self, other: CommitCounts) -> None:
        self.trained += other.trained
        self.dropped += other.dropped
        self.duplicates += other.duplicates
        for mine, theirs in (
            (self.drop_reasons, other.drop_reasons),
            (self.entry_positions, other.entry_positions),
            (self.entry_errors, other.entry_errors),
        ):
            for key, count in theirs.items():
                mine[key] = mine.get(key, 0) + count


@dataclass(frozen=True)
class EntrySummary:
    """Progress of one entry over this rank's slots."""

    slots: int
    min_passes_done: int
    max_passes_done: int
    max_open_passes: int
    trained: int
    dropped: int


class SourcePositionLedger:
    """The done positions of every (entry, slot) whose samples one rank trains."""

    def __init__(self, *, reset_changed_entries: bool = False) -> None:
        self.reset_changed_entries: bool = reset_changed_entries
        self.slots: dict[tuple[str, int], SlotLedger] = {}

    def commit(self, trained_tags: Iterable[str], dropped_tags: Iterable[str]) -> CommitCounts:
        """Mark the positions of one trained batch done: its trained samples' tags and its discarded ones'."""
        counts = CommitCounts()
        for tag in trained_tags:
            decoded = SourceTag.decode(tag)
            if decoded.own is not None:
                self._mark(decoded.own, None, counts)
            for record, reason in decoded.drops:
                self._mark(record, reason, counts)
        for tag in dropped_tags:
            for record, reason in SourceTag.decode(tag).as_drops(DROP_PACKER):
                self._mark(record, reason, counts)
        return counts

    def _mark(self, record: PositionRecord, drop_reason: str | None, counts: CommitCounts) -> None:
        key = (record.entry, record.slot)
        ledger = self.slots.get(key)
        if ledger is None or not ledger.matches(record):
            if ledger is not None:
                if not self.reset_changed_entries:
                    raise SourcePositionError(
                        f"Entry {record.entry!r} slot {record.slot} changed: the ledger has pass length "
                        f"{ledger.pass_length} and signature {ledger.signature}, a committed sample has "
                        f"{record.pass_length} and {record.signature}."
                    )
                log.warning(
                    f"[SourcePositions] Restarting the ledger of changed entry {record.entry!r} slot {record.slot}.",
                    rank0_only=False,
                )
            ledger = SlotLedger(record.pass_length, record.signature)
            self.slots[key] = ledger
        if not ledger.mark(record, trained=drop_reason is None):
            counts.duplicates += 1
            return
        counts.entry_positions[record.entry] = counts.entry_positions.get(record.entry, 0) + 1
        if drop_reason is None:
            counts.trained += 1
        else:
            counts.dropped += 1
            counts.drop_reasons[drop_reason] = counts.drop_reasons.get(drop_reason, 0) + 1
            if drop_reason in ERROR_DROP_REASONS:
                counts.entry_errors[record.entry] = counts.entry_errors.get(record.entry, 0) + 1

    def entry_states(self) -> dict[str, dict[int, dict[str, Any]]]:
        """The saved state of every slot, grouped by entry, as readers take it."""
        states: dict[str, dict[int, dict[str, Any]]] = {}
        for (entry, slot), ledger in self.slots.items():
            states.setdefault(entry, {})[slot] = ledger.state_dict()
        return states

    def remove_entries(self, keep: set[str]) -> list[str]:
        """Forget the entries that are no longer in the loader tree; returns their names."""
        removed = sorted({entry for entry, _ in self.slots if entry not in keep})
        self.slots = {key: ledger for key, ledger in self.slots.items() if key[0] in keep}
        return removed

    def adopt_slots(self, adopted: dict[str, dict[int, dict[str, Any]]]) -> tuple[int, int]:
        """Make this rank's slots of each portable entry in ``adopted`` exactly the given saved states.

        A portable entry's slot is read on whichever rank holds its data now (``PortableSlots``): the slots this rank
        saved but no longer reads are forgotten, as their new rank saves them from now on. Returns the numbers of slots
        forgotten and adopted.
        """
        kept = {key: ledger for key, ledger in self.slots.items() if key[0] not in adopted}
        forgotten = len(self.slots) - len(kept)
        for entry, slot_states in adopted.items():
            for slot, state in slot_states.items():
                kept[(entry, int(slot))] = SlotLedger.from_state_dict(state)
        self.slots = kept
        return forgotten, sum(len(slot_states) for slot_states in adopted.values())

    def summary(self) -> dict[str, EntrySummary]:
        grouped: dict[str, list[SlotLedger]] = {}
        for (entry, _), ledger in self.slots.items():
            grouped.setdefault(entry, []).append(ledger)
        return {
            entry: EntrySummary(
                slots=len(ledgers),
                min_passes_done=min(ledger.passes_done for ledger in ledgers),
                max_passes_done=max(ledger.passes_done for ledger in ledgers),
                max_open_passes=max(ledger.open_pass_count for ledger in ledgers),
                trained=sum(ledger.trained for ledger in ledgers),
                dropped=sum(ledger.dropped for ledger in ledgers),
            )
            for entry, ledgers in sorted(grouped.items())
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "format": LEDGER_FORMAT,
            "slots": [[entry, slot, ledger.state_dict()] for (entry, slot), ledger in sorted(self.slots.items())],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("format") != LEDGER_FORMAT:
            raise SourcePositionError(f"Unsupported source-position ledger format {state.get('format')!r}.")
        self.slots = {
            (str(entry), int(slot)): SlotLedger.from_state_dict(slot_state)
            for entry, slot, slot_state in state["slots"]
        }


class _Registry:
    """Process-wide handoff between the checkpoint callback and the loader that configures the readers.

    The callback puts a rank's restored ledger here when the checkpoint loads; the loader takes it
    before its workers start and records the entries it configured, which the callback keeps, and the
    saved slots this rank adopted from other ranks for its portable entries (``PortableSlots``).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded_state: dict[str, Any] | None = None
        self._adopted_slots: dict[str, dict[int, dict[str, Any]]] | None = None
        self.configured_entries: frozenset[str] | None = None
        # The configured entries this rank reads; None when it reads all of them. A portable entry is read on the ranks
        # that hold its data only.
        self.read_entries: frozenset[str] | None = None
        # Per portable entry, the number of slots that read it on all ranks.
        self.portable_slot_counts: dict[str, int] | None = None
        # Per portable entry, the loader-tree path of the reader that configured it (CAM UVA's ``action``). Progress
        # reports sum a reader's thousands of portable entries into one row.
        self.portable_paths: dict[str, str] | None = None

    def put_loaded_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._loaded_state = state

    def take_loaded_state(self) -> dict[str, Any] | None:
        with self._lock:
            state, self._loaded_state = self._loaded_state, None
            return state

    def put_adopted_slots(self, adopted: dict[str, dict[int, dict[str, Any]]]) -> None:
        with self._lock:
            self._adopted_slots = adopted

    def take_adopted_slots(self) -> dict[str, dict[int, dict[str, Any]]] | None:
        """Per portable entry, the saved states of the slots this rank now reads, once per configuration."""
        with self._lock:
            adopted, self._adopted_slots = self._adopted_slots, None
            return adopted

    def reset(self) -> None:
        """Forget every handoff, as in a new process."""
        with self._lock:
            self._loaded_state = None
            self._adopted_slots = None
        self.configured_entries = None
        self.read_entries = None
        self.portable_slot_counts = None
        self.portable_paths = None


REGISTRY = _Registry()


@dataclass(frozen=True)
class PortableSlots:
    """What a reader of portable entries configured on this rank.

    A reader whose slots follow its data layout rather than the rank (CAM UVA's action mixture: a node's data shard is
    claimed by its host) may read a slot on another rank after a resume than the rank that saved it. It gathers every
    rank's saved slots of its entries, and this rank adopts the states of the slots it now reads; the trainer callback
    replaces its own slots of these entries with them.
    """

    # Every entry of the reader, the same on every rank.
    entries: tuple[str, ...]
    # Per entry, the saved states of the slots this rank now reads; an entry with none maps to an empty dict.
    adopted: dict[str, dict[int, dict[str, Any]]]
    # The entries with at least one slot on this rank.
    read_entries: frozenset[str]
    # Per entry, the number of slots that read it on all ranks.
    slot_counts: dict[str, int]


def merge_portable_slot_states(
    gathered: Iterable[dict[str, dict[int, dict[str, Any]]]],
) -> dict[tuple[str, int], dict[str, Any]]:
    """Every rank's saved slot states of portable entries, by (entry, slot); a slot saved twice must agree."""
    merged: dict[tuple[str, int], dict[str, Any]] = {}
    for states in gathered:
        for entry, slot_states in states.items():
            for slot, state in slot_states.items():
                key = (str(entry), int(slot))
                previous = merged.setdefault(key, state)
                if previous is not state and previous != state:
                    raise SourcePositionError(
                        f"Two ranks saved different positions of entry {key[0]!r} slot {key[1]}: a portable slot must "
                        "be saved by the one rank that reads it."
                    )
    return merged


@dataclass(frozen=True)
class SourcePositionAssignment:
    """What the loader tree gives one reader: its entry name and the saved states of this rank's slots."""

    entry: str
    slot_states: dict[int, dict[str, Any]] = field(default_factory=dict)
    reset_changed_entries: bool = False

    def open_cursor(self, *, slot: int, total_slots: int, row_ids: np.ndarray, source: str = "") -> SlotCursor:
        """The cursor of one slot over its rows; a slot without rows cannot keep the guarantee.

        Readers give every slot rows, copies of them (``copied_slot_positions``) when the entry has few, so only an
        entry without rows leaves a slot none. ``source`` names the tables ``row_ids`` point into (``slot_signature``).
        """
        if len(row_ids) == 0:
            raise SourcePositionError(
                f"Entry {self.entry!r} has no rows for slot {slot} of {total_slots}: its row-index cache, or its "
                "filter, leaves it no rows at all. Remove the entry or fix its rows."
            )
        return SlotCursor(
            entry=self.entry,
            slot=slot,
            pass_length=len(row_ids),
            signature=slot_signature(row_ids, total_slots, source),
            saved_state=self.slot_states.get(slot),
            reset_changed_entries=self.reset_changed_entries,
        )


class SlotCursor:
    """A reader's view of its slot: which positions are done, and the tags of the samples it yields.

    It is used on one thread: the reader's iterator thread, which also pulls the prefetch inputs.
    """

    def __init__(
        self,
        *,
        entry: str,
        slot: int,
        pass_length: int,
        signature: str,
        saved_state: dict[str, Any] | None = None,
        reset_changed_entries: bool = False,
    ) -> None:
        self.entry: str = entry
        self.slot: int = slot
        ledger = SlotLedger(pass_length, signature)
        if saved_state is not None:
            saved = SlotLedger.from_state_dict(saved_state)
            if saved.pass_length == pass_length and saved.signature == signature:
                ledger = saved
            elif not reset_changed_entries:
                raise SourcePositionError(
                    f"Entry {entry!r} slot {slot} changed since the checkpoint: it saved pass length "
                    f"{saved.pass_length} and signature {saved.signature}, the slot now has {pass_length} and "
                    f"{signature}. The rows, their tables, the filter, the row-index version, the world size or the "
                    "worker count differ. "
                    "Restore them, or restart the changed entries with reset_changed_entries=True."
                )
            else:
                log.warning(
                    f"[SourcePositions] Entry {entry!r} slot {slot} changed since the checkpoint; restarting it.",
                    rank0_only=False,
                )
        self.ledger: SlotLedger = ledger
        # The pass the reader reads next: the oldest open pass at first, then one pass after another.
        self.next_pass: int = ledger.passes_done
        self._pending_drops: list[DropRecord] = []
        # The reading guards' counts (``_iter_slot_passes``): passes in a row that produced no sample, and row builds in
        # a row that raised. They live here, not in one pass's generator, because a mixture iterates a finite reader
        # again after every pass, and that new generator must continue the counts.
        self.empty_passes: int = 0
        self.consecutive_errors: int = 0

    @property
    def first_pass(self) -> int:
        """The oldest open pass when the cursor was opened, where reading resumes."""
        return self.ledger.passes_done

    @property
    def pass_length(self) -> int:
        return self.ledger.pass_length

    @property
    def pending_drops(self) -> int:
        return len(self._pending_drops)

    def record(self, pass_index: int, offset: int, *, part: int = 0, parts: int = 1) -> PositionRecord:
        return PositionRecord(
            entry=self.entry,
            slot=self.slot,
            pass_index=pass_index,
            offset=offset,
            pass_length=self.ledger.pass_length,
            signature=self.ledger.signature,
            part=part,
            parts=parts,
        )

    def drop(self, pass_index: int, offset: int, reason: str, *, part: int = 0, parts: int = 1) -> None:
        """Hold a dropped position until the next sample of this slot carries it."""
        self._pending_drops.append((self.record(pass_index, offset, part=part, parts=parts), reason))

    def tag(self, pass_index: int, offset: int, *, part: int = 0, parts: int = 1) -> str:
        """The tag of a yielded sample, carrying every drop held since the previous one."""
        tag = SourceTag(
            own=self.record(pass_index, offset, part=part, parts=parts), drops=tuple(self._pending_drops)
        ).encode()
        self._pending_drops.clear()
        return tag

    def iter_pass_blocks(self, pass_index: int, block_size: int, shuffle_seed: int | None) -> Iterator[np.ndarray]:
        """Offsets of one pass in blocks of contiguous offsets, optionally in shuffled block order, less done ones."""
        if block_size < 1:
            raise ValueError(f"block_size must be positive, got {block_size}.")
        starts = list(range(0, self.pass_length, block_size))
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(starts)
        for start in starts:
            stop = min(start + block_size, self.pass_length)
            offsets = np.arange(start, stop, dtype=np.int64)
            done = self.ledger.done_mask(pass_index, start, stop)
            if done is not None:
                offsets = offsets[~done]
            if len(offsets):
                yield offsets


_Method = TypeVar("_Method", bound=Callable[..., Any])
# Reader method overrides marked as keeping source positions (``source_positions_safe``).
_SAFE_OVERRIDES: set[Callable[..., Any]] = set()


def source_positions_safe(method: _Method) -> _Method:
    """Mark a reader's override of an iteration method as keeping source positions.

    The override must yield its base reader's samples with their tags, and drop none without reporting it; then
    ``check_source_position_overrides`` accepts it.
    """
    _SAFE_OVERRIDES.add(method)
    return method


def check_source_position_overrides(reader: object, base: type, names: tuple[str, ...]) -> None:
    """Raise when ``reader``'s class overrides one of ``base``'s iteration methods ``names`` without marking it.

    A reader tags samples in ``base``'s iteration; an override that reads rows its own way, or transforms the samples,
    could lose or duplicate positions.
    """
    for name in names:
        method = getattr(type(reader), name)
        if method is not getattr(base, name) and method not in _SAFE_OVERRIDES:
            raise NotImplementedError(
                f"{type(reader).__name__} overrides {name}; source positions need {base.__name__}'s {name}, or an "
                "override marked @source_positions_safe that yields its samples with their tags."
            )


class _Table(Protocol):
    @property
    def num_rows(self) -> int: ...

    def to_pydict(self) -> dict[str, list[Any]]: ...


_Prefetch = Callable[[Iterable[Any], Callable[[Any], Any], int], Iterator[Any]]


def build_in_order(items: Iterable[Any], build: Callable[[Any], Any], max_concurrent: int) -> Iterator[Any]:
    """A ``prefetch`` that builds one item at a time on the reader's thread, for a build that is not thread-safe."""
    del max_concurrent
    return map(build, items)


# What a reader builds from one row: one sample, None to drop the row, or the samples of a row that yields several (its
# parts), in a fixed order, with None for a part that failed. A part is done once trained or dropped, a row once all its
# parts are, so a row must give the same number of parts on every read.
BuiltRow = dict[str, Any] | list[dict[str, Any] | None] | None


def built_samples(built: BuiltRow) -> list[dict[str, Any]]:
    """The samples of a built row, for a reader that sets fields on each before they are tagged."""
    if built is None:
        return []
    if isinstance(built, dict):
        return [built]
    return [sample for sample in built if sample is not None]


def _take_with_retries(
    take: Callable[[list[int]], _Table], row_ids: list[int], *, attempts: int, delay_s: float, label: str
) -> _Table | None:
    for attempt in range(1, attempts + 1):
        try:
            return take(row_ids)
        except Exception as error:  # noqa: BLE001 - the rows are dropped after the last attempt
            if attempt == attempts:
                log.warning(
                    f"[SourcePositions] {label}: dropping {len(row_ids)} rows after {attempts} failed takes: {error}",
                    rank0_only=False,
                )
                return None
            log.warning(
                f"[SourcePositions] {label}: take of {len(row_ids)} rows failed (attempt {attempt}/{attempts}), "
                f"retrying: {error}",
                rank0_only=False,
            )
            time.sleep(delay_s * attempt)
    return None


@dataclass
class _PassCounts:
    """One pass of a slot: positions read, samples produced, and positions lost to failed takes."""

    attempted: int = 0
    produced: int = 0
    take_failures: int = 0


def _tag_built_row(cursor: SlotCursor, pass_index: int, offset: int, built: BuiltRow) -> Iterator[dict[str, Any]]:
    """Tag the samples of one built row; hold the failed row, or each failed part, as a build drop.

    A row of several parts skips the parts a resumed pass has already done.
    """
    if isinstance(built, dict):
        built[SOURCE_POSITION_KEY] = cursor.tag(pass_index, offset)
        yield built
        return
    if not built:
        cursor.drop(pass_index, offset, DROP_BUILD)
        return
    parts = len(built)
    done = cursor.ledger.done_parts(pass_index, offset)
    for part, sample in enumerate(built):
        if part in done:
            continue
        if sample is None:
            cursor.drop(pass_index, offset, DROP_BUILD, part=part, parts=parts)
            continue
        sample[SOURCE_POSITION_KEY] = cursor.tag(pass_index, offset, part=part, parts=parts)
        yield sample


def _iter_slot_passes(
    cursor: SlotCursor,
    *,
    pass_items: Callable[[int, _PassCounts], Iterator[tuple[int, Any]]],
    build: Callable[[Any, int], BuiltRow],
    prefetch: _Prefetch,
    max_concurrent: int,
    infinite: bool,
    label: str,
    max_consecutive_errors: int,
    rejection_errors: tuple[type[Exception], ...] = (),
) -> Iterator[dict[str, Any]]:
    """Read a slot pass by pass from ``cursor.next_pass`` and tag every sample.

    ``pass_items(pass_index, counts)`` yields ``(offset, item)`` for each position of the pass that is not done, and
    counts in ``counts`` the positions it reads and those its fetches lose. ``build(item, pass_index)`` makes the
    position's row (see ``BuiltRow``). ``prefetch(items, fn, max_concurrent)`` runs the builds concurrently and yields
    their results in input order, pulling inputs on this thread. An infinite reader reads one pass after another; a
    finite one reads the next pass and stops, so a mixture that iterates it again continues with the following pass
    instead of repeating one. A build that raises drops its row with a warning: as a ``DROP_BUILD`` when the error is
    one of ``rejection_errors`` (the reader's way to reject a row's content), otherwise as a ``DROP_BUILD_ERROR``.
    ``max_consecutive_errors`` raising builds in a row raise, as do ``_MAX_EMPTY_PASSES`` passes in a row without a
    sample. Both counts are kept on the cursor, so they carry over when a mixture iterates a finite reader again.
    """
    if max_consecutive_errors < 1:
        raise ValueError(f"max_consecutive_errors must be positive, got {max_consecutive_errors}.")
    while True:
        current_pass = cursor.next_pass
        counts = _PassCounts()

        def _build_item(
            entry: tuple[int, Any], pass_index: int = current_pass
        ) -> tuple[int, BuiltRow, Exception | None]:
            offset, item = entry
            try:
                return offset, build(item, pass_index), None
            except Exception as error:  # noqa: BLE001 - dropped with a warning; raised when every row fails
                return offset, None, error

        for offset, built, error in prefetch(pass_items(current_pass, counts), _build_item, max_concurrent):
            if error is not None:
                cursor.consecutive_errors += 1
                if cursor.consecutive_errors >= max_consecutive_errors:
                    raise RuntimeError(
                        f"[SourcePositions] {label}: the last {cursor.consecutive_errors} row builds raised."
                    ) from error
                rejected = isinstance(error, rejection_errors)
                log.warning(
                    f"[SourcePositions] {label}: dropping the row at pass {current_pass} offset {offset}, whose build "
                    f"{'rejected it' if rejected else 'raised'}: {error!r}",
                    rank0_only=False,
                )
                cursor.drop(current_pass, offset, DROP_BUILD if rejected else DROP_BUILD_ERROR)
                continue
            cursor.consecutive_errors = 0
            for sample in _tag_built_row(cursor, current_pass, offset, built):
                counts.produced += 1
                yield sample

        if counts.attempted and not counts.produced:
            cursor.empty_passes += 1
            if cursor.empty_passes >= _MAX_EMPTY_PASSES:
                raise RuntimeError(
                    f"[SourcePositions] {label}: {cursor.empty_passes} consecutive passes over {cursor.pass_length} "
                    f"rows produced no sample (pass {current_pass}, {counts.attempted} rows read, "
                    f"{counts.take_failures} in failed takes). Check the row-index filters and the skipped-row warnings."
                )
        elif counts.produced:
            cursor.empty_passes = 0
        cursor.next_pass = current_pass + 1
        if not infinite:
            return


def iter_slot_samples(
    cursor: SlotCursor,
    row_ids: np.ndarray,
    *,
    take: Callable[[list[int]], _Table],
    build: Callable[[dict[str, list[Any]], int, int], BuiltRow],
    prefetch: _Prefetch,
    max_concurrent: int,
    block_size: int,
    shuffle: bool,
    seed: int,
    infinite: bool,
    label: str,
    take_attempts: int = _DEFAULT_TAKE_ATTEMPTS,
    take_retry_delay_s: float = _DEFAULT_TAKE_RETRY_DELAY_S,
    max_consecutive_errors: int = MAX_CONSECUTIVE_SAMPLE_ERRORS,
) -> Iterator[dict[str, Any]]:
    """Read a slot's rows pass by pass from ``cursor.next_pass``, skipping done positions, and tag every sample.

    ``take(row_ids)`` fetches source rows in the requested order and raises on failure; it is tried ``take_attempts``
    times before its rows are dropped. ``build(rows, row_index, pass_index)`` makes the row's samples (see
    ``BuiltRow``). Passes, prefetch and finite reading are as in ``_iter_slot_passes``.
    """
    if len(row_ids) != cursor.pass_length:
        raise ValueError(f"{label}: {len(row_ids)} rows do not match the cursor's pass length {cursor.pass_length}.")

    def _pass_items(pass_index: int, counts: _PassCounts) -> Iterator[tuple[int, tuple[dict[str, list[Any]], int]]]:
        pass_seed = seed + pass_index * 1_000_003
        blocks = cursor.iter_pass_blocks(pass_index, block_size, pass_seed if shuffle else None)
        for block_index, offsets in enumerate(blocks):
            block_row_ids = np.asarray(row_ids[offsets], dtype=np.uint64)
            order = np.argsort(block_row_ids, kind="stable")
            offsets = offsets[order]
            block_row_ids = block_row_ids[order]
            counts.attempted += len(offsets)
            table = _take_with_retries(
                take,
                block_row_ids.tolist(),
                attempts=take_attempts,
                delay_s=take_retry_delay_s,
                label=label,
            )
            if table is not None and table.num_rows != len(offsets):
                log.warning(
                    f"[SourcePositions] {label}: take returned {table.num_rows} of {len(offsets)} rows; dropping "
                    "the block (is the row-index cache stale?).",
                    rank0_only=False,
                )
                table = None
            if table is None:
                for offset in offsets.tolist():
                    cursor.drop(pass_index, offset, DROP_TAKE)
                counts.take_failures += len(offsets)
                continue
            rows = table.to_pydict()
            row_order = list(range(len(offsets)))
            if shuffle:
                random.Random(pass_seed + (block_index + 1) * 1_000_003).shuffle(row_order)
            for row_index in row_order:
                yield int(offsets[row_index]), (rows, row_index)

    def _build_row(item: tuple[dict[str, list[Any]], int], pass_index: int) -> BuiltRow:
        rows, row_index = item
        return build(rows, row_index, pass_index)

    return _iter_slot_passes(
        cursor,
        pass_items=_pass_items,
        build=_build_row,
        prefetch=prefetch,
        max_concurrent=max_concurrent,
        infinite=infinite,
        label=label,
        max_consecutive_errors=max_consecutive_errors,
    )


def iter_slot_offsets(
    cursor: SlotCursor,
    *,
    build: Callable[[int, int], BuiltRow],
    prefetch: _Prefetch,
    max_concurrent: int,
    block_size: int,
    shuffle: bool,
    seed: int,
    infinite: bool,
    label: str,
    max_consecutive_errors: int = MAX_CONSECUTIVE_SAMPLE_ERRORS,
    rejection_errors: tuple[type[Exception], ...] = (),
) -> Iterator[dict[str, Any]]:
    """``iter_slot_samples`` for a reader whose rows need no take, such as an in-memory index of episode spans.

    ``build(offset, pass_index)`` makes the row at ``offset`` of the slot's slice (see ``BuiltRow``). Offsets come in
    blocks of ``block_size``; with ``shuffle`` the blocks and the offsets within each block are in a random order. A
    build that raises one of ``rejection_errors`` rejects its row (a ``DROP_BUILD``), as one that returns None does,
    but it still counts toward ``max_consecutive_errors``.
    """

    def _pass_items(pass_index: int, counts: _PassCounts) -> Iterator[tuple[int, int]]:
        pass_seed = seed + pass_index * 1_000_003
        blocks = cursor.iter_pass_blocks(pass_index, block_size, pass_seed if shuffle else None)
        for block_index, offsets in enumerate(blocks):
            order = offsets.tolist()
            if shuffle:
                random.Random(pass_seed + (block_index + 1) * 1_000_003).shuffle(order)
            counts.attempted += len(order)
            for offset in order:
                yield offset, offset

    return _iter_slot_passes(
        cursor,
        pass_items=_pass_items,
        build=build,
        prefetch=prefetch,
        max_concurrent=max_concurrent,
        infinite=infinite,
        label=label,
        max_consecutive_errors=max_consecutive_errors,
        rejection_errors=rejection_errors,
    )
