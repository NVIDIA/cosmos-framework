# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Which nodes a fleet places workers on: every live node except those holding a known-bad card.

The in-pod card guard (``utils/launch_multinode_eval.sh``) can only react to the card it was
handed, after the job bound and booted. Placing a one-GPU job on a node with a bad card costs
that boot; when a third of the card pool is bad, most offers land on one. Denying such nodes at
submit time is the preventive lever.

The bad cards come from the isaac-card-probe registry (``$ISAAC_BADCARDS_JSON``), whose entries
name their node. Everything here fails open -- no registry, an unreadable one, or a deny list that
would leave too few nodes all mean "do not pin", because pinning to a starved set queues the
fleet and looks like a broken campaign, while not pinning only costs boots.
"""

from __future__ import annotations

import json
from typing import Callable, Mapping, Sequence

MIN_KEEP = 16
MIN_KEEP_FRACTION = 0.25


def denied_nodes(badcards: str | None, log: Callable[[str], None] = print) -> dict[str, str]:
    """``{node_id: reason}`` for every node the registry at ``badcards`` places a bad card on."""
    if not badcards:
        return {}
    try:
        with open(badcards, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError) as exc:
        log(f"[nodes] bad-card registry {badcards!r} unreadable ({exc}); not denying nodes")
        return {}
    cards = raw.get("bad_uuids") if isinstance(raw, dict) else None
    if not isinstance(cards, dict):
        log(f"[nodes] bad-card registry {badcards!r} has no bad_uuids mapping; not denying nodes")
        return {}
    denied: dict[str, str] = {}
    for uuid, entry in cards.items():
        node = entry.get("node") if isinstance(entry, dict) else None
        if node and node not in ("?", "unresolved"):
            denied.setdefault(node, f"bad card {uuid} ({entry.get('provenance', 'unknown')})")
    return denied


def allowed_nodes(
    live: Sequence[str],
    denied: Mapping[str, str],
    *,
    min_keep: int = MIN_KEEP,
    min_fraction: float = MIN_KEEP_FRACTION,
    log: Callable[[str], None] = print,
) -> list[str] | None:
    """The live nodes to pin to, or ``None`` for "do not pin"."""
    if not denied or not live:
        return None
    keep = [node for node in live if node not in denied]
    if len(keep) == len(live):
        return None
    if len(keep) < min_keep or len(keep) < min_fraction * len(live):
        log(f"[nodes] only {len(keep)} of {len(live)} live nodes have no bad card; below the floor, not pinning")
        return None
    log(f"[nodes] pinning to {len(keep)} of {len(live)} live nodes ({len(live) - len(keep)} hold a bad card)")
    return keep
