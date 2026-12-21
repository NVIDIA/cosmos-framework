# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The object-store operations a collection campaign needs, as a protocol.

``sources/objlease.py`` and ``sinks/objindex.py`` are written against :class:`CampaignStore` and
never import a storage client: the implementation (``roles/env/campaign_store.py``) is built by
the role body and injected. Keys are relative to the campaign's prefix.

Only :meth:`CampaignStore.create` needs a store-side guarantee -- exactly one of several
concurrent writers may succeed -- and :func:`prove_exclusion` checks it before a worker relies
on it, because a store that silently ignores the precondition hands every unit to every worker
and nothing downstream notices.
"""

from __future__ import annotations

import uuid
from typing import Mapping, Protocol


class CampaignStore(Protocol):
    def create(self, key: str, body: bytes) -> bool:
        """Write ``key`` only if it does not exist. ``False`` means another writer holds it."""

    def put(self, key: str, body: bytes) -> None:
        """Write ``key`` unconditionally."""

    def read(self, key: str) -> bytes | None:
        """The object's bytes, or ``None`` when it does not exist."""

    def list(self, prefix: str) -> list[tuple[str, float]]:
        """``(key, updated)`` for every object under ``prefix``; ``updated`` is on :meth:`now`'s clock."""

    def now(self) -> float:
        """The store's clock, in epoch seconds. Leases are judged on it, never on a worker's clock."""

    def uri(self, key: str) -> str:
        """An absolute URI for ``key``, for provenance."""

    def upload(self, local_dir: str, files: Mapping[str, str], prefix: str) -> None:
        """Upload ``local_dir/<name>`` to ``prefix/<name>`` for each ``name -> sha256`` in ``files``.

        Raises unless every stored object reports its digest.
        """


class ExclusionError(RuntimeError):
    """The store accepted two create-only writes to one key."""


def prove_exclusion(store: CampaignStore, *, prefix: str = "_work/probes") -> None:
    """Refuse a store whose :meth:`CampaignStore.create` does not exclude a second writer."""
    key = f"{prefix}/{uuid.uuid4().hex}"
    if not store.create(key, b"first"):
        raise ExclusionError(f"exclusion probe could not create the fresh key {key!r}")
    second = store.create(key, b"second")
    if second or store.read(key) != b"first":
        raise ExclusionError(
            f"{type(store).__name__} accepted a second create-only write to {key!r}; a work plane on "
            f"it would give every unit to every worker"
        )
