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

import pytest

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_densevl_add_vision_id_text_matches_processor_template() -> None:
    """DenseVL/Qwen add_vision_id text should stay byte-compatible."""
    from cosmos_framework.data.tokenizer.visual.vlm_prompt_format import densevl_add_vision_id_text

    assert densevl_add_vision_id_text("image", 1) == "Picture 1: "
    assert densevl_add_vision_id_text("video", 2) == "Video 2: "


def test_densevl_add_vision_id_text_rejects_invalid_inputs() -> None:
    """Reject inputs that DenseVL's chat template does not define."""
    from cosmos_framework.data.tokenizer.visual.vlm_prompt_format import densevl_add_vision_id_text

    with pytest.raises(ValueError, match="media_type"):
        densevl_add_vision_id_text("audio", 1)
    with pytest.raises(ValueError, match="one-based"):
        densevl_add_vision_id_text("image", 0)
