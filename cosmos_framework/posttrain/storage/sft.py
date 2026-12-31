# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Router-owned reservations for optional SFT images and session snapshots."""

from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass


@dataclass
class _Row:
    size: int
    owner: str | None
    committed: bool = False


class SFTBudget:
    """Charge each partition/key once across renderers, including while the producer is writing."""

    def __init__(self, max_bytes: int) -> None:
        self._condition = threading.Condition()
        self._rows: dict[str, dict[str, _Row]] = {}
        self._retired: set[str] = set()
        self._stats: Counter[str] = Counter(
            max_bytes=max_bytes,
            live_bytes=0,
            reserved_bytes=0,
            peak_bytes=0,
            unique_originals=0,
            unique_snapshots=0,
            dedup_hits=0,
            rejected=0,
            failed=0,
            uncertain=0,
            recovered=0,
            abandoned=0,
        )

    def stats(self) -> dict[str, int]:
        with self._condition:
            return dict(self._stats)

    def update(self, ns: str, key: str, owner: str, size: int, action: str) -> str:
        if not ns.startswith("sft-") or not key.startswith(("sft/", "snapshot/")) or not owner or size <= 0:
            raise ValueError("Invalid SFT reservation")
        with self._condition:
            if action == "reserve":
                return self._reserve(ns, key, owner, size)
            if action not in ("commit", "abort", "uncertain", "confirm"):
                raise ValueError("Invalid SFT reservation action")
            row = self._rows.get(ns, {}).get(key)
            if action == "abort":
                # Only a producer which never attempted a transfer can release its reservation.
                if row is not None and row.owner == owner and row.size == size:
                    del self._rows[ns][key]
                    self._stats["reserved_bytes"] -= size
                    self._stats["failed"] += 1
                    self._condition.notify_all()
                return "aborted"
            if ns in self._retired and (row is None or row.owner is None):
                return "retired"
            if row is None or row.size != size:
                raise ValueError("Missing SFT reservation")
            if row.committed:
                return "ready"
            if action == "confirm":
                # A retry compared the actual shard bytes against the immutable payload.
                self._stats["recovered"] += 1
            elif row.owner != owner:
                raise ValueError("SFT reservation belongs to another producer")
            row.owner = None
            self._condition.notify_all()
            if action == "uncertain":
                self._stats["uncertain"] += 1
                return "probe"
            row.committed = True
            self._stats["reserved_bytes"] -= size
            self._stats["live_bytes"] += size
            self._stats["unique_originals" if key.startswith("sft/") else "unique_snapshots"] += 1
            return "ready"

    def _reserve(self, ns: str, key: str, owner: str, size: int) -> str:
        def available() -> bool:
            row = self._rows.get(ns, {}).get(key)
            return ns in self._retired or row is None or row.owner in (None, owner)

        # Never wait for budget. A duplicate can wait briefly for its own producer only.
        settled = self._condition.wait_for(available, timeout=5)
        if ns in self._retired:
            self._stats["rejected"] += 1
            return "unavailable"
        row = self._rows.get(ns, {}).get(key)
        if row:
            if row.size != size:
                raise ValueError("SFT payload size changed under an immutable key")
            if row.committed:
                self._stats["dedup_hits"] += 1
                return "ready"
            if row.owner is None or not settled:
                return "probe"
            return "write"
        total = self._stats["reserved_bytes"] + self._stats["live_bytes"] + size
        if self._stats["max_bytes"] and total > self._stats["max_bytes"]:
            self._stats["rejected"] += 1
            return "over_budget"
        self._rows.setdefault(ns, {})[key] = _Row(size, owner)
        self._stats["reserved_bytes"] += size
        self._stats["peak_bytes"] = max(total, self._stats["peak_bytes"])
        return "write"

    def retire(self, ns: str, *, timeout: float = 2.0) -> None:
        """Called after producer shutdown. An absent final acknowledgement cannot prevent cleanup."""
        with self._condition:
            self._retired.add(ns)
            self._condition.notify_all()
            if not self._condition.wait_for(
                lambda: all(row.owner is None for row in self._rows.get(ns, {}).values()), timeout=timeout
            ):
                for row in self._rows[ns].values():
                    if row.owner is not None:
                        row.owner = None
                        self._stats["abandoned"] += 1

    def cleared(self, ns: str) -> None:
        """Return bytes only after every shard confirmed deletion. Repeated cleanup is harmless."""
        with self._condition:
            for row in self._rows.pop(ns, {}).values():
                self._stats["live_bytes" if row.committed else "reserved_bytes"] -= row.size
