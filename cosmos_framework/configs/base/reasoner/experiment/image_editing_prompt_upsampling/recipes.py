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

"""Recipe-system declarations for image-conditioned prompt-upsampler SFT.

The source pointers select only the respective datasets and pin Conversation DB
versions 12387 (259,171 OmniEdit conversations) and 12798 (720,088 NHR-Edit
conversations).
One recipe epoch contains every conversation once; the experiments train two
nominal epochs.
These declarations are registration inputs, not a second ingestion pipeline.
"""

sources = {
    "vlm": {
        "nonsensitive": {
            # Preserve the existing registered object keys and dataset identities.
            "omniedit_prompt_upsampling_kimi_k3_v18_lance": {
                "wdinfo_path": {
                    "train": (
                        "users/snah/image_editing_prompt_upsampling/"
                        "omniedit_prompt_upsampling_kimi_k3_v18/training/source.json"
                    )
                },
                "text_only": False,
            },
            "nhr_edit_prompt_upsampling_kimi_k3_v18_lance": {
                "wdinfo_path": {
                    "train": (
                        "users/snah/image_editing_prompt_upsampling/"
                        "nhr_edit_prompt_upsampling_kimi_k3_v18/training/source.json"
                    )
                },
                "text_only": False,
            },
        }
    }
}

collections = {
    "vlm": {
        "omniedit_prompt_upsampling_kimi_k3_v18_lance": {"omniedit_prompt_upsampling_kimi_k3_v18_lance": 1.0},
        "nhr_edit_prompt_upsampling_kimi_k3_v18_lance": {"nhr_edit_prompt_upsampling_kimi_k3_v18_lance": 1.0},
    }
}

recipes = {
    "cosmos3p5_omniedit_prompt_upsampling_kimi_k3_v18_lance": {
        "omniedit_prompt_upsampling_kimi_k3_v18_lance": {"type": "vlm", "ratio": 1.0},
    },
    "cosmos3p5_nhr_edit_prompt_upsampling_kimi_k3_v18_lance": {
        "nhr_edit_prompt_upsampling_kimi_k3_v18_lance": {"type": "vlm", "ratio": 1.0},
    },
}
