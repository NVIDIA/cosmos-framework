# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Processed media items cross engines as stored objects: written once at render, read back exactly at
generation, refused when the object changed."""

from __future__ import annotations

import base64
import hashlib
from collections import OrderedDict
from pathlib import Path

import pydantic
import pytest

from cosmos_framework.posttrain.roles.rollout.serving import media

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Features(pydantic.BaseModel):
    """The fields of vLLM's ``MultiModalFeatures`` the render hook reads and writes."""

    mm_hashes: dict
    kwargs_data: dict | None = None
    kwargs_refs: dict | None = None


@pytest.fixture
def media_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("AGENT_MEDIA_ROOT", str(tmp_path / "media"))
    monkeypatch.setattr(media, "_processed", OrderedDict())
    monkeypatch.setattr(media, "_processed_bytes", 0)
    return tmp_path / "media"


def test_render_stores_each_item_once_and_keeps_only_references(media_root: Path) -> None:
    items = [b"\x82image one", b"\x82image two", b"\x82image one"]  # the same image appears twice
    encoded = [base64.b64encode(item).decode() for item in items]
    stored = media.store_processed_items(
        _Features(mm_hashes={"image": ["a", "b", "a"]}, kwargs_data={"image": encoded})
    )
    assert stored.kwargs_data is None
    references = stored.kwargs_refs["image"]
    assert [Path(reference["path"]).read_bytes() for reference in references] == items
    assert all(
        r["sha256"] == hashlib.sha256(item).hexdigest() and r["size"] == len(item)
        for r, item in zip(references, items, strict=True)
    )
    assert references[0] == references[2] and len(list(media_root.glob("*.mm"))) == 2
    text_only = _Features(mm_hashes={})
    assert media.store_processed_items(text_only) is text_only and media.store_processed_items(None) is None
    with pytest.raises(ValueError, match="not cache references"):
        media.store_processed_items(_Features(mm_hashes={"image": ["a"]}, kwargs_data={"image": [None]}))


def test_generation_reads_back_the_rendered_item_and_refuses_a_changed_one(
    media_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("vllm")
    from vllm.entrypoints.scale_out.token_in_token_out.mm_serde import encode_mm_kwargs_item
    from vllm.multimodal.inputs import (
        MultiModalBatchedField,
        MultiModalFieldElem,
        MultiModalFlatField,
        MultiModalKwargsItem,
    )

    def item(offset: int) -> MultiModalKwargsItem:
        pixels = (torch.arange(24, dtype=torch.float32).reshape(4, 6) + offset).to(torch.bfloat16)  # [P,D]
        return MultiModalKwargsItem(
            {
                "pixel_values": MultiModalFieldElem(data=pixels, field=MultiModalFlatField(slices=[slice(0, 4)])),
                "image_grid_thw": MultiModalFieldElem(
                    data=torch.tensor([1, 2, 2]), field=MultiModalBatchedField(keep_on_cpu=True)
                ),
            }
        )

    rendered = [item(0), item(100)]
    features = _Features(
        mm_hashes={"image": ["a", "b"]}, kwargs_data={"image": [encode_mm_kwargs_item(i) for i in rendered]}
    )
    first, second = media.store_processed_items(features).kwargs_refs["image"]
    # Room for one item: reading the second evicts the first, which is then read and checked again.
    monkeypatch.setenv("AGENT_MEDIA_CACHE_BYTES", str(first["size"]))
    read = media.processed_item(first)
    assert read == rendered[0] and read["pixel_values"].data.dtype == torch.bfloat16
    assert type(read["image_grid_thw"].field) is MultiModalBatchedField and read["image_grid_thw"].field.keep_on_cpu
    assert media.processed_item(second) == rendered[1]
    Path(first["path"]).write_bytes(Path(second["path"]).read_bytes())
    with pytest.raises(ValueError, match="missing bytes or changed"):
        media.processed_item(first)
    with pytest.raises(ValueError, match="no SHA-256 name"):
        media.processed_item({"sha256": "../" + first["sha256"], "size": first["size"]})
