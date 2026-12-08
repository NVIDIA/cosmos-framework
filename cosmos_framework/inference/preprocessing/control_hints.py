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

"""On-the-fly edge / blur controls for Transfer on the standalone route (RF-032-4 T1; transfer_plan.md section 3.C.3 D-B2 amended).

``apply_transfer_control_augmentor`` is the original ``packages/cosmos3/cosmos3/transfer.py:398-424``. The Canny and
bilateral-blur augmentors are the retained ``datasets/augmentors/transfer_control_input/control_input.py`` implementations
(``M-2.6-retained``; Area A's reuse ruling, tracked change note 78380552: retained implementations stay, inference consumers reuse
them, no second owner). They are bound function-locally by their retained spelling (SPEC I-4d scoped entries in
``checks/refactor_rules.toml``) so that the installed-wheel surface imports this module without the legacy trees; until
the assembly rewrite to ``cosmos_framework.datasets.generator.*`` an on-the-fly edge / blur request needs the repository root on ``sys.path``
(declared cost of the reuse, README "Standalone Nano inference"). Precomputed ``control_path`` hints never reach this module.
"""

import torch

from cosmos_framework.inference.preprocessing.omni_requests import (
    PresetBlurStrength,
    PresetEdgeThreshold,
    TransferHintKey,
)


def apply_transfer_control_augmentor(
    input_frames: torch.Tensor,
    *,
    hint_key: TransferHintKey,
    preset_edge_threshold: PresetEdgeThreshold,
    preset_blur_strength: PresetBlurStrength,
) -> torch.Tensor:
    """Compute edge/blur transfer controls on the fly from uint8 input frames."""
    from cosmos_framework.datasets.generator.augmentors.transfer_control_input.control_input import (
        AddControlInputBlur,
        AddControlInputEdge,
    )

    data_dict = {"input_video": input_frames}
    if hint_key == TransferHintKey.EDGE:
        augmentor = AddControlInputEdge(
            input_keys=["input_video"],
            output_keys=["control_input_edge"],
            use_random=False,
            preset_strength=preset_edge_threshold,
        )
    elif hint_key == TransferHintKey.BLUR:
        augmentor = AddControlInputBlur(
            input_keys=["input_video"],
            output_keys=["control_input_blur"],
            use_random=False,
            downup_preset=preset_blur_strength,
        )
    else:
        raise ValueError(f"On-the-fly control generation is unsupported for '{hint_key}'")
    output = augmentor(data_dict)
    return output[f"control_input_{hint_key}"]
