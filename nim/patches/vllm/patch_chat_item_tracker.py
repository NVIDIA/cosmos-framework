# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Release the chat item tracker's media callbacks once they are taken for resolving.

``AsyncMultiModalContentParser.parse_video`` registers
``partial(self._video_with_uuid_async, video_url, uuid)`` with its tracker, and the parser
keeps the tracker in ``_tracker``. The tracker's ``_items_by_modality`` lists are never
cleared, so every request leaves a parser <-> tracker reference cycle that holds the
whole ``video_url`` (a base64 data URL, ~25 MB for a 20 s 1080p clip). Reference counting
cannot free it. Python's cyclic collector only runs after enough container objects are
allocated, and a few dozen requests per second hold gigabytes in the meantime. With
``--api-server-count`` N the API server processes grew by ~1 GiB per minute each until the
pod ran out of memory.

``AsyncMultiModalItemTracker.resolve_items`` is the only place that consumes the lists, so
it clears them once it has taken the callbacks to run.
"""

from importlib.util import find_spec
from pathlib import Path
import sys


def _vllm_root() -> Path:
    spec = find_spec("vllm")
    locations = None if spec is None else spec.submodule_search_locations
    if not locations:
        raise RuntimeError("Installed vllm package was not found")
    return Path(next(iter(locations)))


PATH = _vllm_root() / "renderers" / "chat_utils.py"
if not PATH.exists():
    raise RuntimeError(f"[patch_chat_item_tracker] target not found: {PATH}")

text = PATH.read_text()

MARKER = "# Patched by Cosmos3: drop the item callbacks once taken"

# The whole stretch of AsyncMultiModalItemTracker.resolve_items is matched, so any upstream
# change to it fails the build instead of being silently skipped.
OLD = (
    "        item_groups = list(self._items_by_modality.items())\n"
    "        items = [item for _, group in item_groups for item in group]\n"
    "        results = await asyncio.gather(\n"
    "            *(item() for item in items), return_exceptions=True\n"
    "        )\n"
    "        for result in results:\n"
    "            if isinstance(result, BaseException):\n"
)
NEW = (
    "        item_groups = list(self._items_by_modality.items())\n"
    "        items = [item for _, group in item_groups for item in group]\n"
    f"        {MARKER}. They hold the\n"
    "        # request's media URL and the parser, which holds this tracker: a cycle that\n"
    "        # only the cyclic collector can free.\n"
    "        self._items_by_modality.clear()\n"
    "        results = await asyncio.gather(\n"
    "            *(item() for item in items), return_exceptions=True\n"
    "        )\n"
    "        for result in results:\n"
    "            if isinstance(result, BaseException):\n"
)

if MARKER in text and NEW in text:
    print("[patch_chat_item_tracker] already patched, skipping")
    sys.exit(0)

if text.count(OLD) != 1:
    raise RuntimeError(
        "[patch_chat_item_tracker] expected vllm pattern "
        f"(AsyncMultiModalItemTracker.resolve_items) not found exactly once in {PATH}; "
        "patch was not applied"
    )

PATH.write_text(text.replace(OLD, NEW))
print("[patch_chat_item_tracker] AsyncMultiModalItemTracker.resolve_items now clears its items")
