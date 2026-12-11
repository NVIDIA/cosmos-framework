# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
