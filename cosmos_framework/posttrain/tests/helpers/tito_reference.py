# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The previous TITO continuation (render the whole history and the history before it, continue the suffix), kept
only as the reference the dummy continuation must equal (test fixture).

Ported from ``Tito.prepare`` of main ``2cb149ac10`` (its append/branch path): the input it would give the model
for one continuation of a parent snapshot.
"""

from __future__ import annotations

import copy
from collections.abc import Awaitable, Callable

from cosmos_framework.posttrain.roles.rollout.serving.media import MediaOccurrence, RenderedPrompt
from cosmos_framework.posttrain.roles.rollout.serving.tito import ContinuationFamily, Snapshot
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject

Render = Callable[[JsonObject], Awaitable[RenderedPrompt]]


def _continued_features(
    parent: JsonObject | None, current: JsonObject | None, base_length: int, exact_length: int
) -> JsonObject | None:
    if current is None:
        return None
    result = copy.deepcopy(current)
    previous_ranges = (parent or {}).get("mm_placeholders", {})
    for modality, spans in result["mm_placeholders"].items():
        old = previous_ranges.get(modality, [])
        for index, span in enumerate(spans):
            if index < len(old):
                spans[index] = copy.deepcopy(old[index])
            else:
                if span["offset"] < base_length:
                    raise ValueError("new media overlaps the inherited TITO prefix")
                span["offset"] += exact_length - base_length
    return result


async def reference_continuation(
    render: Render, family: ContinuationFamily, parent: Snapshot, chat: JsonObject
) -> tuple[tuple[int, ...], JsonObject | None, tuple[MediaOccurrence, ...]]:
    """The previous algorithm's prompt token ids, features and media occurrences for continuing ``parent``."""
    messages = chat["messages"]
    full = await render(chat)
    base = await render({**chat, "messages": messages[: len(parent.history)], "add_generation_prompt": False})
    if full.token_ids[: len(base.token_ids)] != base.token_ids:
        raise ValueError("template_rewrite: the previous algorithm would not continue the parent's tokens")
    suffix = full.token_ids[len(base.token_ids) :]
    ids = parent.token_ids + family.continuation(parent.token_ids, base.token_ids, suffix)
    features = _continued_features(parent.features, full.features, len(base.token_ids), len(ids) - len(suffix))
    return ids, features, full.media
