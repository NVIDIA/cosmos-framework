# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Materialize a campaign store's published packages as a local campaign root.

Each index record names its package's blobs and their sha256. A package is downloaded into a
private directory, every file is verified against its record, and only then is it renamed to
``<out>/<task>/<package_id>/`` -- the staged layout ``campaign/reconcile.py`` validates and files.
Packages already present under ``<out>`` (staged or filed) are skipped, so a fetch is resumable, and
fetches that overlap on one ``<out>`` each download into their own directory.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass, field

from cosmos_framework.posttrain.campaign.census import landed_on_disk
from cosmos_framework.posttrain.embodied.campaign_store import CampaignStore
from cosmos_framework.posttrain.embodied.sinks.objindex import INDEX, IndexEntry


@dataclass
class FetchReport:
    fetched: int = 0
    present: int = 0
    corrupt: list[str] = field(default_factory=list)

    def line(self) -> str:
        return f"fetched {self.fetched}, already present {self.present}, corrupt {len(self.corrupt)}"


def fetch(store: CampaignStore, out: str) -> FetchReport:
    report = FetchReport()
    present = landed_on_disk(out)
    for key, _ in store.list(f"{INDEX}/"):
        raw = store.read(key)
        if raw is None:
            continue
        entry = IndexEntry.from_bytes(raw)
        if entry.package_id in present:
            report.present += 1
            continue
        os.makedirs(os.path.join(out, "_tmp"), exist_ok=True)
        tmp = tempfile.mkdtemp(prefix=f"{entry.package_id}-fetch-", dir=os.path.join(out, "_tmp"))
        try:
            bad = _download(store, entry, tmp)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        if bad:
            report.corrupt.append(f"{entry.package_id}: {bad}")
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        dest = os.path.join(out, entry.task, entry.package_id)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        try:
            os.rename(tmp, dest)
        except OSError:
            if not os.path.exists(os.path.join(dest, "READY")):
                raise
            shutil.rmtree(tmp, ignore_errors=True)  # an overlapping fetch published it first
            report.present += 1
            continue
        report.fetched += 1
    return report


def _download(store: CampaignStore, entry: IndexEntry, into: str) -> str:
    """Download and verify every file of ``entry``; return the first problem, or ``""``."""
    for name, digest in sorted(entry.files.items()):
        body = store.read(f"{entry.blob_prefix}/{name}")
        if body is None:
            return f"{name} is missing from the store"
        if hashlib.sha256(body).hexdigest() != digest:
            return f"{name} does not match its recorded sha256"
        with open(os.path.join(into, name), "wb") as f:
            f.write(body)
    return ""
