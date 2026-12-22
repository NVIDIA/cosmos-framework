# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Trace v7 media references restore the exact recorded strings and processed bytes, or fail."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.trace_refs import (
    MEDIA_REF,
    externalize,
    processed_items,
    restore,
    trajectory_reader,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

PNG = bytes(range(256)) * 16  # 4 KiB of image bytes


def _store(root: Path, data: bytes, suffix: str) -> str:
    digest = hashlib.sha256(data).hexdigest()
    (root / "media").mkdir(exist_ok=True)
    (root / "media" / f"{digest}{suffix}").write_bytes(data)
    return f"media/{digest}{suffix}"


def _request(url: str, raw: str) -> dict:
    return {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Compare."}, {"type": "image_url", "image_url": {"url": url}}],
            },
            {
                "role": "tool",
                "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": raw}}],
            },
        ]
    }


def test_media_strings_restore_byte_for_byte(tmp_path: Path) -> None:
    sources = {hashlib.sha256(PNG).hexdigest(): _store(tmp_path, PNG, ".source")}
    raw = base64.b64encode(PNG).decode()
    original = _request("data:image/png;base64," + raw, raw)
    stored = externalize(original, sources)
    text = json.dumps(stored)
    assert raw not in text and text.count(MEDIA_REF) == 2
    assert stored["messages"][0]["content"][0] == original["messages"][0]["content"][0]
    assert restore(stored, trajectory_reader(tmp_path)) == original


def test_strings_that_cannot_restore_exactly_stay_inline(tmp_path: Path) -> None:
    sources = {hashlib.sha256(PNG).hexdigest(): _store(tmp_path, PNG, ".source")}
    canonical = base64.b64encode(PNG).decode()
    assert canonical.endswith("==") and canonical[-3] in "AQgw"
    # The stored original's bytes, but nonzero unused bits: base64 that does not re-encode identically.
    loose = canonical[:-3] + chr(ord(canonical[-3]) + 1) + "=="
    assert base64.b64decode(loose) == PNG and loose != canonical
    other = base64.b64encode(PNG[::-1]).decode()  # no stored original
    for url in ("data:image/png;base64," + loose, "data:image/png;base64," + other, "data:image/png," + "a" * 2048):
        value = _request(url, other)
        assert externalize(value, sources) == value


@pytest.mark.parametrize("stored", [True, False], ids=["with-stored-media", "without"])
def test_client_objects_shaped_like_a_reference_restore_as_written(tmp_path: Path, stored: bool) -> None:
    sources = {hashlib.sha256(PNG).hexdigest(): _store(tmp_path, PNG, ".source")} if stored else {}
    raw = base64.b64encode(PNG).decode()
    value = {
        **_request("data:image/png;base64," + raw, raw),
        "metadata": {MEDIA_REF: "client value", "nested": [{MEDIA_REF: {"literal": {MEDIA_REF: 1}}}]},
    }
    written = externalize(value, sources)
    assert (raw in json.dumps(written)) is not stored
    assert restore(json.loads(json.dumps(written)), trajectory_reader(tmp_path)) == value


def test_a_changed_or_escaping_reference_fails(tmp_path: Path) -> None:
    path = _store(tmp_path, PNG, ".source")
    raw = base64.b64encode(PNG).decode()
    stored = externalize(_request("data:image/png;base64," + raw, raw), {hashlib.sha256(PNG).hexdigest(): path})
    (tmp_path / path).write_bytes(PNG[:-1] + b"\0")
    with pytest.raises(ValueError, match="does not restore"):
        restore(stored, trajectory_reader(tmp_path))
    escaping = {MEDIA_REF: {"object": "../outside.source", "prefix": "", "sha256": "0" * 64}}
    with pytest.raises(ValueError, match="leaves the trajectory"):
        restore(escaping, trajectory_reader(tmp_path))


def test_processed_items_read_v7_objects_and_v6_inline_bytes(tmp_path: Path) -> None:
    items = [b"\x82item-one", b"\x82item-two" * 100]
    references = []
    for data in items:
        path = _store(tmp_path, data, ".mm")
        references.append({"path": path, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)})
    read = trajectory_reader(tmp_path)
    assert processed_items({"kwargs_refs": {"image": references}}, read) == {"image": items}
    v6 = {"kwargs_data": {"image": [base64.b64encode(data).decode() for data in items]}}
    assert processed_items(v6, read) == {"image": items}
    assert processed_items({}, read) == {}
    (tmp_path / references[1]["path"]).write_bytes(items[0])
    with pytest.raises(ValueError, match="missing bytes or changed"):
        processed_items({"kwargs_refs": {"image": references}}, read)
