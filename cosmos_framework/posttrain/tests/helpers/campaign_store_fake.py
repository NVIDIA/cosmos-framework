# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""In-memory ``CampaignStore`` with a settable clock, for offline work-plane tests."""

from __future__ import annotations

import hashlib
import os
import threading
from typing import Mapping


class FakeCampaignStore:
    """Thread-safe, so several workers in one process can share it.

    ``excludes=False`` models a store that silently ignores the create-only precondition.
    ``fail_uploads`` makes every upload raise.
    """

    def __init__(self, *, clock: float = 1_000_000.0, excludes: bool = True) -> None:
        self.objects: dict[str, tuple[bytes, float]] = {}
        self.clock = clock
        self.excludes = excludes
        self.fail_uploads = False
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def create(self, key: str, body: bytes) -> bool:
        with self._lock:
            self.calls.append("create")
            if key in self.objects and self.excludes:
                return False
            self.objects[key] = (bytes(body), self.clock)
            return True

    def put(self, key: str, body: bytes) -> None:
        with self._lock:
            self.calls.append("put")
            self.objects[key] = (bytes(body), self.clock)

    def read(self, key: str) -> bytes | None:
        with self._lock:
            self.calls.append("read")
            found = self.objects.get(key)
            return None if found is None else found[0]

    def list(self, prefix: str) -> list[tuple[str, float]]:
        with self._lock:
            self.calls.append("list")
            return sorted((k, v[1]) for k, v in self.objects.items() if k.startswith(prefix))

    def now(self) -> float:
        return self.clock

    def uri(self, key: str) -> str:
        return f"fake://{key}"

    def upload(self, local_dir: str, files: Mapping[str, str], prefix: str) -> None:
        if self.fail_uploads:
            raise OSError("injected upload failure")
        for name, digest in files.items():
            with open(os.path.join(local_dir, name), "rb") as f:
                body = f.read()
            assert hashlib.sha256(body).hexdigest() == digest, name
            self.put(f"{prefix}/{name}", body)

    def keys(self, prefix: str = "") -> list[str]:
        return sorted(k for k in self.objects if k.startswith(prefix))
