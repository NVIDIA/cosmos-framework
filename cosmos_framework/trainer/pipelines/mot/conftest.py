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

"""Apply the finite RF-028 original-test CPU classification overlay."""

from pathlib import Path

import pytest

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_APPROVED_CPU_ORIGINAL_NODE_IDS = frozenset(
    {
        "cosmos_framework/trainer/pipelines/mot/"
        "omni_composition_original_test.py::TestMultiviewVAEEncoding::"
        "test_encodes_control_and_target_per_camera",
        "cosmos_framework/trainer/pipelines/mot/"
        "omni_composition_original_test.py::TestMultiviewVAEEncoding::"
        "test_single_view_per_camera_encoding_normalizes_uint8",
        "cosmos_framework/trainer/pipelines/mot/"
        "omni_composition_original_test.py::TestMultiviewVAEEncoding::"
        "test_rejects_inconsistent_multiview_length",
    }
)


def _canonical_collected_node_id(item: pytest.Item) -> str | None:
    try:
        relative_path = item.path.resolve().relative_to(_REPOSITORY_ROOT).as_posix()
    except ValueError:
        return None
    delimiter = item.nodeid.find("::")
    suffix = item.nodeid[delimiter:] if delimiter >= 0 else ""
    return relative_path + suffix


@pytest.hookimpl(tryfirst=True, specname="pytest_collection_modifyitems")
def pytest_collection_mark_approved_cpu_originals(items: list[pytest.Item]) -> None:
    """Mark only the three registry-approved RF-028 originals as CPU tests."""
    for item in items:
        if _canonical_collected_node_id(item) in _APPROVED_CPU_ORIGINAL_NODE_IDS:
            item.add_marker(pytest.mark.CPU)
