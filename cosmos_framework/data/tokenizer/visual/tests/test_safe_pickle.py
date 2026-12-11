# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for restricted legacy media pickle decoding."""

from __future__ import annotations

import pickle
from collections import OrderedDict
from pathlib import Path

import pytest
from PIL import Image

from cosmos_framework.data.tokenizer.visual.safe_pickle import load_restricted_pickle

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _write_sentinel(path: str) -> None:
    """Record whether an unsafe pickle reducer was executed."""
    Path(path).write_text("executed", encoding="utf-8")


class _MaliciousPayload:
    """Test payload whose reducer must never execute."""

    sentinel_path: Path

    def __init__(self, sentinel_path: Path) -> None:
        self.sentinel_path = sentinel_path

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return _write_sentinel, (str(self.sentinel_path),)


def test_load_restricted_pickle_accepts_passive_media_data() -> None:
    """Legacy media dictionaries should retain passive built-in values."""
    expected = OrderedDict(
        [
            ("image_0.jpg", b"image-bytes"),
            ("metadata", {"sizes": [1, 2], "valid": True, "buffer": bytearray(b"x")}),
        ]
    )

    decoded = load_restricted_pickle(pickle.dumps(expected, protocol=pickle.HIGHEST_PROTOCOL))

    assert decoded == expected


def test_load_restricted_pickle_accepts_legacy_pil_images() -> None:
    """Legacy media rows may contain a pickled PIL image object."""
    expected = Image.new("RGB", (2, 2), color=(10, 20, 30))

    decoded = load_restricted_pickle(pickle.dumps({"image": expected}, protocol=pickle.HIGHEST_PROTOCOL))

    assert isinstance(decoded["image"], Image.Image)
    assert decoded["image"].size == expected.size
    assert decoded["image"].tobytes() == expected.tobytes()


def test_load_restricted_pickle_rejects_global_reducer(tmp_path: Path) -> None:
    """A malicious reducer should be rejected before its callable executes."""
    sentinel_path = tmp_path / "pickle_executed"
    payload = pickle.dumps(_MaliciousPayload(sentinel_path), protocol=pickle.HIGHEST_PROTOCOL)

    with pytest.raises(pickle.UnpicklingError, match="Unsafe pickle global"):
        load_restricted_pickle(payload)

    assert not sentinel_path.exists()


def test_load_restricted_pickle_rejects_trailing_data() -> None:
    """Only one complete pickle object should be accepted per payload."""
    payload = pickle.dumps({"image": b"bytes"}) + b"unexpected"

    with pytest.raises(pickle.UnpicklingError, match="trailing data"):
        load_restricted_pickle(payload)
