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

"""Route contract of the on-the-fly edge / blur controls (RF-032-4 T1).

Legacy oracle: ``packages/cosmos3/cosmos3/transfer.py:398-424`` ``apply_transfer_control_augmentor`` and the retained
``datasets/augmentors/transfer_control_input/control_input.py`` ``AddControlInputEdge`` / ``AddControlInputBlur`` (unchanged
since T). The adapter must produce exactly what the retained classes produce for the inference call shape (``use_random=False``,
one preset); the retained spelling of the classes is read here by the route's own test (``test_exact_imports`` entries).
"""

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from cosmos_framework.datasets.generator.augmentors.transfer_control_input.control_input import (
    AddControlInputBlur,
    AddControlInputEdge,
)
from cosmos_framework.inference.preprocessing import control_hints
from cosmos_framework.inference.preprocessing.images_test import _vl_dump, _vl_function
from cosmos_framework.inference.preprocessing.omni_requests import (
    PresetBlurStrength,
    PresetEdgeThreshold,
    TransferHintKey,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _frames() -> torch.Tensor:
    rng = np.random.default_rng(1)
    return torch.from_numpy(rng.integers(0, 256, size=(3, 4, 48, 64), dtype=np.uint8))  # [3,T,H,W]


@pytest.mark.parametrize("preset", list(PresetEdgeThreshold))
def test_edge_matches_the_retained_augmentor(preset: PresetEdgeThreshold) -> None:
    frames = _frames()
    expected = AddControlInputEdge(
        input_keys=["input_video"], output_keys=["control_input_edge"], use_random=False, preset_strength=preset
    )({"input_video": frames})["control_input_edge"]
    actual = control_hints.apply_transfer_control_augmentor(
        frames,
        hint_key=TransferHintKey.EDGE,
        preset_edge_threshold=preset,
        preset_blur_strength=PresetBlurStrength.MEDIUM,
    )
    assert actual.dtype == torch.uint8 and tuple(actual.shape) == (3, 4, 48, 64)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("preset", list(PresetBlurStrength))
def test_blur_matches_the_retained_augmentor(preset: PresetBlurStrength) -> None:
    frames = _frames()
    expected = AddControlInputBlur(
        input_keys=["input_video"], output_keys=["control_input_blur"], use_random=False, downup_preset=preset
    )({"input_video": frames})["control_input_blur"]
    actual = control_hints.apply_transfer_control_augmentor(
        frames,
        hint_key=TransferHintKey.BLUR,
        preset_edge_threshold=PresetEdgeThreshold.MEDIUM,
        preset_blur_strength=preset,
    )
    assert actual.dtype == torch.uint8 and tuple(actual.shape) == (3, 4, 48, 64)
    assert torch.equal(actual, expected)


def test_depth_seg_wsm_are_not_computed_on_the_fly() -> None:
    for key in (TransferHintKey.DEPTH, TransferHintKey.SEG, TransferHintKey.WSM):
        with pytest.raises(ValueError, match=f"On-the-fly control generation is unsupported for '{key}'"):
            control_hints.apply_transfer_control_augmentor(
                _frames(),
                hint_key=key,
                preset_edge_threshold=PresetEdgeThreshold.MEDIUM,
                preset_blur_strength=PresetBlurStrength.MEDIUM,
            )


