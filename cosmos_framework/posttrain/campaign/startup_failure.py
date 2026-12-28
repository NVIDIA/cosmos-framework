# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Classify why a worker job failed, from its log or its create error.

Two kinds matter to a fleet:

- **shared** failures -- auth refused, a missing object, a kernel the card cannot run, a full disk
  -- hit every worker the same way. One is a bad job; the same one on two jobs is the campaign's
  setup, and starting more workers only spends attempts. :mod:`campaign.admission` holds on them.
- **integrity** failures say the campaign itself is inconsistent -- workers planned differently,
  or a store that does not exclude a second writer. No further worker may start.
"""

from __future__ import annotations

import re
from typing import Literal, Sequence

#: Messages this repository raises when a campaign is inconsistent (``_bind_plan`` in the lease
#: sources; ``embodied/campaign_store.prove_exclusion``).
INTEGRITY_MARKERS = ("plan mismatch", "accepted a second create-only write")

SHARED_MARKERS = ("NoSuchKey", "no kernel image", "incompatible-kernel", "No space left on device")

# An HTTP 401/403 as a whole word, not one group of a digit-grouped number (Kit timestamps such
# as "[2,403,862ms]", versions such as "1.403.0").
_AUTH_CODE = re.compile(r"(?<!\w)(?<!\d[,.])(401|403)(?!\w)(?![,.]\d)")
_AUTH_WORD = re.compile(r"Forbidden|Unauthorized|AccessDenied|authentication|credential", re.I)


def failure_category(text: str, markers: Sequence[str] = SHARED_MARKERS) -> str | None:
    """The shared failure ``text`` shows, or ``None``.

    An auth failure needs the status code and an auth word on the same line: a log with
    "credential written" on one line and "[2,403,862ms]" on another is not one.
    """
    for line in text.splitlines():
        codes = set(_AUTH_CODE.findall(line))
        if codes and _AUTH_WORD.search(line):
            return "403" if "403" in codes else "401"
    lowered = text.lower()
    return next((marker for marker in markers if marker.lower() in lowered), None)


def classify(
    text: str,
    *,
    integrity: Sequence[str] = INTEGRITY_MARKERS,
    shared: Sequence[str] = SHARED_MARKERS,
) -> tuple[Literal["integrity", "shared"], str] | None:
    lowered = text.lower()
    if marker := next((m for m in integrity if m.lower() in lowered), None):
        return "integrity", marker
    if category := failure_category(text, shared):
        return "shared", category
    return None
