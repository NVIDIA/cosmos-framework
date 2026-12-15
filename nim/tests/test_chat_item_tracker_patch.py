# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""patch_chat_item_tracker.py frees the chat item tracker's media callbacks after resolving."""

import asyncio
import gc
import os
import subprocess
import sys
import weakref
from pathlib import Path

import pytest

PATCH = Path(__file__).resolve().parents[1] / "patches" / "vllm" / "patch_chat_item_tracker.py"

# AsyncMultiModalItemTracker.resolve_items as vLLM 0.32.0 ships it, with the surrounding
# classes reduced to what the cycle needs.
CHAT_UTILS_UPSTREAM = '''\
import asyncio
from collections import defaultdict
from functools import partial
from typing import Any


def _resolve_items(items, mm_processor, modality_order):
    return items, None


class AsyncMultiModalItemTracker:
    def __init__(self):
        self._items_by_modality = defaultdict(list)
        self._model_config = type("Config", (), {"is_multimodal_model": False})()
        self.mm_processor = None
        self._modality_order = []

    def add(self, modality, item):
        self._items_by_modality[modality].append(item)

    async def resolve_items(
        self,
    ):
        if not self._items_by_modality:
            return None, None

        item_groups = list(self._items_by_modality.items())
        items = [item for _, group in item_groups for item in group]
        results = await asyncio.gather(
            *(item() for item in items), return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException):
                # Gathering with return_exceptions=True lets every task finish
                # (or itself fail) before we raise, instead of abandoning
                # still-in-flight fetches (real network/thread-pool work) the
                # moment the first one fails.
                raise result

        resolved_items_by_modality: dict[str, list[Any]] = {}
        result_idx = 0
        for modality, group in item_groups:
            next_result_idx = result_idx + len(group)
            resolved_items_by_modality[modality] = results[result_idx:next_result_idx]
            result_idx = next_result_idx

        mm_processor = (
            self.mm_processor if self._model_config.is_multimodal_model else None
        )
        return _resolve_items(
            resolved_items_by_modality,
            mm_processor,
            self._modality_order,
        )

    def create_parser(
        self, mm_processor_kwargs=None
    ):
        return AsyncMultiModalContentParser(
            self, mm_processor_kwargs=mm_processor_kwargs
        )


class AsyncMultiModalContentParser:
    def __init__(self, tracker, mm_processor_kwargs=None):
        self._tracker = tracker

    async def _video_with_uuid_async(self, video_url, uuid):
        if video_url == "bad":
            raise ValueError("cannot load video")
        return video_url, uuid

    def parse_video(self, video_url, uuid=None):
        self._tracker.add("video", partial(self._video_with_uuid_async, video_url, uuid))
'''


def _run_patch(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    return subprocess.run(
        [sys.executable, str(PATCH)], env=env, capture_output=True, text=True, check=False
    )


def _prepare_fake_vllm(tmp_path: Path, text: str) -> Path:
    package = tmp_path / "vllm"
    (package / "renderers").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "renderers" / "__init__.py").write_text("")
    target = package / "renderers" / "chat_utils.py"
    target.write_text(text)
    return target


def _namespace(source: str) -> dict:
    namespace: dict = {}
    exec(source, namespace)
    return namespace


def _resolve_one(chat_utils: dict, video_url) -> weakref.ref:
    tracker = chat_utils["AsyncMultiModalItemTracker"]()
    parser = tracker.create_parser()
    parser.parse_video(video_url)
    asyncio.run(tracker.resolve_items())
    return weakref.ref(parser)


def test_upstream_tracker_keeps_parser_alive_until_gc():
    chat_utils = _namespace(CHAT_UTILS_UPSTREAM)
    gc.collect()
    gc.disable()
    try:
        parser_ref = _resolve_one(chat_utils, "data:video/mp4;base64,AAAA")
        # The cycle parser -> tracker -> items -> partial -> bound method -> parser.
        assert parser_ref() is not None
    finally:
        gc.enable()
        gc.collect()


def test_patch_frees_the_parser_without_the_cyclic_collector(tmp_path):
    target = _prepare_fake_vllm(tmp_path, CHAT_UTILS_UPSTREAM)

    first = _run_patch(tmp_path)
    assert first.returncode == 0, first.stderr
    patched = target.read_text()
    chat_utils = _namespace(patched)

    gc.collect()
    gc.disable()
    try:
        parser_ref = _resolve_one(chat_utils, "data:video/mp4;base64,AAAA")
        assert parser_ref() is None
    finally:
        gc.enable()


def test_patch_still_returns_the_resolved_items(tmp_path):
    _prepare_fake_vllm(tmp_path, CHAT_UTILS_UPSTREAM)
    assert _run_patch(tmp_path).returncode == 0
    chat_utils = _namespace((tmp_path / "vllm" / "renderers" / "chat_utils.py").read_text())

    tracker = chat_utils["AsyncMultiModalItemTracker"]()
    tracker.create_parser().parse_video("a", "uuid-a")
    tracker.create_parser().parse_video("b", "uuid-b")

    items, _ = asyncio.run(tracker.resolve_items())
    assert items == {"video": [("a", "uuid-a"), ("b", "uuid-b")]}


def test_patch_releases_items_when_a_callback_fails(tmp_path):
    _prepare_fake_vllm(tmp_path, CHAT_UTILS_UPSTREAM)
    assert _run_patch(tmp_path).returncode == 0
    chat_utils = _namespace((tmp_path / "vllm" / "renderers" / "chat_utils.py").read_text())

    tracker = chat_utils["AsyncMultiModalItemTracker"]()
    tracker.create_parser().parse_video("bad")
    with pytest.raises(ValueError, match="cannot load video"):
        asyncio.run(tracker.resolve_items())
    assert not tracker._items_by_modality


def test_patch_is_idempotent(tmp_path):
    target = _prepare_fake_vllm(tmp_path, CHAT_UTILS_UPSTREAM)

    assert _run_patch(tmp_path).returncode == 0
    installed = target.read_text()
    second = _run_patch(tmp_path)

    assert second.returncode == 0, second.stderr
    assert "already patched" in second.stdout
    assert target.read_text() == installed


@pytest.mark.parametrize(
    "drifted",
    [
        "# incompatible future vllm source\n",
        # Same method, changed gather call: the patch must not touch a method it does not know.
        CHAT_UTILS_UPSTREAM.replace("return_exceptions=True", "return_exceptions=False"),
        # The sync tracker's resolve_items is not the one to patch; two copies are ambiguous.
        CHAT_UTILS_UPSTREAM + "\n" + CHAT_UTILS_UPSTREAM.split("class AsyncMultiModalItemTracker")[1],
    ],
    ids=["unknown-file", "changed-gather", "ambiguous"],
)
def test_patch_fails_closed_on_unknown_upstream(tmp_path, drifted):
    target = _prepare_fake_vllm(tmp_path, drifted)

    result = _run_patch(tmp_path)

    assert result.returncode != 0
    assert "expected vllm pattern" in result.stderr
    assert target.read_text() == drifted
