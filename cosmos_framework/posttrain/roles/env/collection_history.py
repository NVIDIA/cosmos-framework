# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Process-local, exact replay protection for a single collector lifetime."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator


class LocalHistory:
    """Keep historical keys off the Python heap without expiring late duplicates.

    SQLite's empty filename creates a private temporary database, deleted on close.
    A new launch gets a fresh index. Durable attempt receipts still govern resume.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect("", isolation_level=None, check_same_thread=False)
        self._db.execute("PRAGMA cache_size = -512")
        self._db.execute("CREATE TABLE history (key TEXT PRIMARY KEY, identity TEXT NOT NULL) WITHOUT ROWID")

    def claim(self, key: tuple[str, ...], identity: str = "") -> bool:
        """Return True once per key. A reused key must still name the same registration."""
        encoded = json.dumps(key, separators=(",", ":"))
        with self._lock:
            cursor = self._db.execute("INSERT OR IGNORE INTO history VALUES (?, ?)", (encoded, identity))
            if cursor.rowcount:
                return True
            if self._db.execute("SELECT identity FROM history WHERE key = ?", (encoded,)).fetchone() != (identity,):
                raise ValueError("Conflicting collection registration")
            return False

    def contains(self, key: tuple[str, ...]) -> bool:
        encoded = json.dumps(key, separators=(",", ":"))
        with self._lock:
            return self._db.execute("SELECT 1 FROM history WHERE key = ?", (encoded,)).fetchone() is not None

    def items(self) -> Iterator[tuple[tuple[str, ...], str]]:
        """Stream the index after all producers have stopped."""
        with self._lock:
            cursor = self._db.execute("SELECT key, identity FROM history")
        while True:
            with self._lock:
                row = cursor.fetchone()
            if row is None:
                break
            yield tuple(json.loads(row[0])), row[1]

    def close(self) -> None:
        with self._lock:
            self._db.close()
