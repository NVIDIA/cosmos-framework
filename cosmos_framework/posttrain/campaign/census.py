# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""What a campaign has landed, read from the packages themselves.

The truth is the set of published packages -- ``READY`` directories under a root, or index records
in a campaign store. Worker reports and ``.done`` claim markers are derived beliefs: a worker that
died after publishing reported nothing, and ``.done`` is a dispatch cache. So the campaign's
coverage is computed here, against the plan.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Mapping

from cosmos_framework.posttrain.embodied.campaign_store import CampaignStore
from cosmos_framework.posttrain.embodied.sink import package_id_for
from cosmos_framework.posttrain.embodied.sinks.objindex import INDEX, IndexEntry
from cosmos_framework.posttrain.embodied.sinks.package import FILED
from cosmos_framework.posttrain.embodied.unit import WorkUnit


def _has_ready(path: str) -> bool:
    return os.path.exists(os.path.join(path, "READY"))


def _dirs(path: str) -> list[str]:
    try:
        return sorted(e.name for e in os.scandir(path) if e.is_dir())
    except OSError:
        return []


def landed_on_disk(root: str) -> dict[str, str]:
    """``{package_id: status}`` for every published package under ``root``.

    ``staged`` is ``<root>/<task>/<package_id>/``, as the sink wrote it; ``success`` and ``failure``
    are packages the reconciler validated and filed. Directories starting with ``_`` are not tasks.
    """
    out: dict[str, str] = {}
    for task in _dirs(root):
        if task.startswith("_") or task == FILED:
            continue
        for pid in _dirs(os.path.join(root, task)):
            if _has_ready(os.path.join(root, task, pid)):
                out[pid] = "staged"
    for task in _dirs(os.path.join(root, FILED)):
        for status in ("success", "failure"):
            for pid in _dirs(os.path.join(root, FILED, task, status)):
                if _has_ready(os.path.join(root, FILED, task, status, pid)):
                    out[pid] = status
    return out


def landed_in_store(store: CampaignStore) -> dict[str, str]:
    """``{package_id: outcome}`` for every index record in ``store``."""
    out: dict[str, str] = {}
    for key, _ in store.list(f"{INDEX}/"):
        raw = store.read(key)
        if raw is not None:
            entry = IndexEntry.from_bytes(raw)
            out[entry.package_id] = entry.outcome
    return out


@dataclass
class Census:
    planned: int
    landed: int
    by_status: Counter = field(default_factory=Counter)
    by_task: dict[str, tuple[int, int]] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    unplanned: list[str] = field(default_factory=list)

    def line(self) -> str:
        statuses = " ".join(f"{k}={v}" for k, v in sorted(self.by_status.items()))
        return f"{self.landed}/{self.planned} episodes landed ({statuses}); {len(self.missing)} missing"


def census(units: Iterable[WorkUnit], landed: Mapping[str, str]) -> Census:
    """Coverage of the planned episodes by ``landed`` (``{package_id: status}``)."""
    planned: dict[str, str] = {}
    for unit in units:
        for key in unit.episodes:
            planned[package_id_for(key)] = key.task
    per_task: dict[str, list[int]] = {}
    for pid, task in planned.items():
        counts = per_task.setdefault(task, [0, 0])
        counts[1] += 1
        counts[0] += pid in landed
    hit = [pid for pid in planned if pid in landed]
    return Census(
        planned=len(planned),
        landed=len(hit),
        by_status=Counter(landed[pid] for pid in hit),
        by_task={task: (c[0], c[1]) for task, c in sorted(per_task.items())},
        missing=sorted(set(planned) - set(landed)),
        unplanned=sorted(set(landed) - set(planned)),
    )
