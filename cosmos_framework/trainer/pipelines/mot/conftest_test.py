# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Validate the finite RF-028 original-test CPU collection hook."""

from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.trainer.pipelines.mot.conftest import (
    _APPROVED_CPU_ORIGINAL_NODE_IDS,
    _REPOSITORY_ROOT,
    _canonical_collected_node_id,
    pytest_collection_mark_approved_cpu_originals,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
_TARGET = Path("cosmos_framework/trainer/pipelines/mot/omni_composition_original_test.py")


class _FakeItem:
    path: Path
    nodeid: str
    markers: list[str]

    def __init__(self, path: Path, nodeid: str) -> None:
        self.path = path
        self.nodeid = nodeid
        self.markers = []

    def add_marker(self, marker: Any) -> None:
        self.markers.append(marker.name)


@pytest.mark.parametrize("node_id", sorted(_APPROVED_CPU_ORIGINAL_NODE_IDS))
def test_rf028_cpu_original_hook_marks_only_complete_registered_ids(node_id: str) -> None:
    suffix = node_id[node_id.index("::") :]
    item = _FakeItem(_REPOSITORY_ROOT / _TARGET, "working/directory/prefix.py" + suffix)

    assert _canonical_collected_node_id(item) == node_id
    pytest_collection_mark_approved_cpu_originals([item])  # type: ignore[list-item]

    assert item.markers == ["CPU"]


@pytest.mark.parametrize(
    ("relative_path", "suffix"),
    [
        (_TARGET, "::TestMultiviewVAEEncoding::test_unregistered_sibling"),
        (_TARGET, "::TestMultiviewVAEEncoding::test_encodes_control_and_target_per_camera[variant]"),
        (_TARGET.with_name("other_test.py"), "::TestMultiviewVAEEncoding::test_encodes_control_and_target_per_camera"),
        (
            Path(str(_TARGET) + ".extra"),
            "::TestMultiviewVAEEncoding::test_encodes_control_and_target_per_camera",
        ),
        (
            Path("cosmos_framework/migration/.work/pytest/rf028-unlisted.py"),
            "::TestMultiviewVAEEncoding::test_encodes_control_and_target_per_camera",
        ),
        (_TARGET, ""),
    ],
)
def test_rf028_cpu_original_hook_leaves_unregistered_items_unchanged(relative_path: Path, suffix: str) -> None:
    item = _FakeItem(_REPOSITORY_ROOT / relative_path, "arbitrary/prefix.py" + suffix)

    pytest_collection_mark_approved_cpu_originals([item])  # type: ignore[list-item]

    assert item.markers == []


def test_rf028_cpu_original_hook_rejects_paths_outside_repository() -> None:
    item = _FakeItem(
        _REPOSITORY_ROOT.parent / "rf028-unlisted.py",
        "arbitrary.py::TestMultiviewVAEEncoding::test_encodes_control_and_target_per_camera",
    )

    assert _canonical_collected_node_id(item) is None
    pytest_collection_mark_approved_cpu_originals([item])  # type: ignore[list-item]
    assert item.markers == []
