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

"""Pytest fixtures and resource-selection policy for cosmos3 tokenizer tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch  # noqa: F401

_REPOSITORY_ROOT = Path(__file__).resolve().parents[5]
_TASK_TYPES_TEST_PATH = "cosmos_framework/data/tokenizer/visual/tests/test_task_types.py"
_APPROVED_CPU_NODE_SUFFIXES = frozenset(
    {
        "test_get_task_family_uses_delimited_exact_markers[image_rec_p16-image_rec]",
        "test_get_task_family_uses_delimited_exact_markers[davis_720p_image_rec-image_rec]",
        "test_get_task_family_uses_delimited_exact_markers[tokenbench_video_rec_480p_fps16-video_rec]",
        "test_get_task_family_uses_delimited_exact_markers[imagenet_image_text-image_text]",
        "test_get_task_family_uses_delimited_exact_markers[s4_vlm_image_vqa_guardrail-image_vqa]",
        "test_get_task_family_uses_delimited_exact_markers[rec_tokenbench_fps16_480p-None]",
        "test_get_task_family_uses_delimited_exact_markers[notimage_rec_p16-None]",
        "test_get_task_family_rejects_ambiguous_names",
        "test_normalize_task_type_accepts_homogeneous_collated_metadata",
        "test_normalize_task_type_rejects_mixed_collated_metadata",
        "test_normalize_task_type_accepts_uniform_tuple_batch",
        "test_task_type_is_uses_validated_family",
    }
)
_APPROVED_CPU_NODE_IDS = frozenset(f"{_TASK_TYPES_TEST_PATH}::{suffix}" for suffix in _APPROVED_CPU_NODE_SUFFIXES)


def _canonical_node_id(item: pytest.Item) -> str | None:
    """Return a repository-root-relative ID independent of pytest's rootdir."""
    try:
        relative_path = item.path.resolve().relative_to(_REPOSITORY_ROOT).as_posix()
    except ValueError:
        return None
    _, separator, suffix = item.nodeid.partition("::")
    return f"{relative_path}::{suffix}" if separator else relative_path


@pytest.hookimpl(tryfirst=True, specname="pytest_collection_modifyitems")
def pytest_collection_mark_approved_cpu_originals(items: list[pytest.Item]) -> None:
    """Apply the finite S-10 CPU overlay to the 12 approved B1 originals."""
    for item in items:
        if _canonical_node_id(item) in _APPROVED_CPU_NODE_IDS:
            item.add_marker(pytest.mark.CPU)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep GPU-classified tokenizer tests behind an explicit GPU test run."""
    # The level / device options come from the monorepo's root conftest; a checkout without them (the released
    # package) runs its own selection, so the defaults keep this hook inert there.
    if (
        not config.getoption("--L1", default=False)
        or config.getoption("--all", default=False)
        or config.getoption("--CPU", default=False)
        or config.getoption("--GPU", default=False)
    ):
        return
    gpu_opt_in = pytest.mark.skip(reason="SKIPPING tokenizer GPU test; run with --L1 --GPU")
    for item in items:
        if "GPU" in item.keywords:
            item.add_marker(gpu_opt_in)
