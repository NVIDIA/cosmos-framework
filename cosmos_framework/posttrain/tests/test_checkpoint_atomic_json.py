# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Concurrent controller/checkpoint publication retains complete private records."""

import json
import stat
from concurrent.futures import ThreadPoolExecutor

import pytest

from cosmos_framework.posttrain.checkpoint.io import atomic_write_json

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_concurrent_atomic_json_writes_are_complete_and_private(tmp_path):
    path = tmp_path / "state.json"

    def publish(index):
        atomic_write_json(str(path), {"index": index, "values": [index] * 100}, mode=0o600, allow_nan=False)
        data = json.loads(path.read_text())
        assert data["values"] == [data["index"]] * 100

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(publish, range(32)))
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert list(tmp_path.iterdir()) == [path]


def test_serialization_failure_preserves_existing_json_and_removes_temporary(tmp_path):
    path = tmp_path / "state.json"
    atomic_write_json(str(path), {"complete": True})
    with pytest.raises(ValueError):
        atomic_write_json(str(path), {"invalid": float("nan")}, allow_nan=False)
    assert json.loads(path.read_text()) == {"complete": True}
    assert list(tmp_path.iterdir()) == [path]
