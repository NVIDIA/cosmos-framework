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

"""Tests for evaluation module.

Verifies that:
1. Metric computation functions work correctly
2. FIDComputer accumulates features properly
"""

import pytest

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("task_type", "expected_resize_target"),
    [
        ("davis_720p_image_rec", None),
        ("rec_davis_720x1280", None),
        ("rec_davis_480x864", None),
        ("imagenet_image_rec", 256),
        ("rec_imagenet_256", 256),
    ],
)
def test_image_reconstruction_metric_resize_contract(
    task_type: str,
    expected_resize_target: int | None,
) -> None:
    """Only declared DAVIS fixed-view tasks may bypass metric-side resizing."""
    from cosmos_framework.evaluation.tokenizer.visual.protocol import (
        get_image_reconstruction_metric_resize_target,
    )

    assert get_image_reconstruction_metric_resize_target(task_type) == expected_resize_target


def test_image_reconstruction_metric_resize_contract_rejects_deprecated_online_davis_task() -> None:
    """The deprecated online DAVIS 480p identity must fail before producing metrics."""
    from cosmos_framework.evaluation.tokenizer.visual.protocol import (
        get_image_reconstruction_metric_resize_target,
    )

    with pytest.raises(ValueError, match="DAVIS 480p task.*deprecated"):
        get_image_reconstruction_metric_resize_target("davis_480p_image_rec")


@pytest.mark.parametrize(
    "task_type",
    ["davis_720p_image_rec_v2", "rec_davis_720x1280_v2", "davis_unknown_image_rec"],
)
def test_image_reconstruction_metric_resize_contract_rejects_unknown_davis_tasks(task_type: str) -> None:
    """Unknown DAVIS identities must not silently inherit ImageNet's 256 resize."""
    from cosmos_framework.evaluation.tokenizer.visual.protocol import (
        get_image_reconstruction_metric_resize_target,
    )

    with pytest.raises(ValueError, match="Unrecognized DAVIS image-reconstruction task"):
        get_image_reconstruction_metric_resize_target(task_type)
