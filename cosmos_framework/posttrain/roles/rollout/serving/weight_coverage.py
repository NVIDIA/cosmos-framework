# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Account for checkpoint bytes covered by a verified TP reload. Not a transport byte counter."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable
from typing import Any


def tp_coverage(
    sources: list,
    layout: Callable[[str], tuple[str, bool]],
    wire: list | None,
    *,
    reasons_by_source: dict[str, str] | None = None,
    full_reason: str | None = None,
) -> dict[str, Any]:
    """Summarize validated source/descriptor pairs once. Emit only after all workers commit.

    A full-size tensor with recorded copy operations is *not* a reduction. The denominator
    includes every eligible source, even if all of its targets had to stay native.
    """
    import torch

    groups: dict[str, Counter[str]] = defaultdict(Counter)
    reasons: Counter[str] = Counter()
    eligible = sliced = expert = 0
    for bucket, sent in zip(sources, wire if wire is not None else sources, strict=True):
        for (name, shape, dtype), (_, delivered_shape, _) in zip(bucket, sent, strict=True):
            kind, parallel = layout(name)
            group = groups[kind]
            width = getattr(torch, dtype.removeprefix("torch.")).itemsize
            size = math.prod(shape) * width
            delivered = math.prod(delivered_shape) * width
            group["sources"] += 1
            group["source_bytes"] += size
            group["delivered_bytes"] += delivered
            if not parallel:
                group["replicated"] += 1
                continue
            eligible += size
            if delivered < size:
                group["sharded"] += 1
                group["sharded_bytes"] += size
                sliced += size
                if kind.startswith("routed_experts."):
                    expert += size
            elif wire is not None or full_reason is not None:
                group["fallback"] += 1
                reason = full_reason or (reasons_by_source or {}).get(name, "no_slice_reduction")
                reasons[f"{kind}:{reason}"] += 1
            else:
                group["full"] += 1
    return dict(
        mode="tp_shards" if wire is not None else "full",
        eligible_bytes=eligible,
        sharded_bytes=sliced,
        expert_sharded_bytes=expert,
        fallback_reasons=dict(reasons),
        groups=dict(groups),
    )
