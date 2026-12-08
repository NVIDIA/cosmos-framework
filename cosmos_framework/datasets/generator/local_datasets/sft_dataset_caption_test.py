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
"""The SFT loader's caption selection: a structured ``caption_json`` window is the training target, serialised verbatim (the
released post-training example with structured-JSON captions pins this); dense captions keep the terminal-period
normalisation and the weighted-style fallback."""

import pytest

from cosmos_framework.datasets.generator.local_datasets.sft_dataset import (
    CAPTION_JSON_KEY,
    _select_caption,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_caption_json_dict_serialized_verbatim_no_trailing_period() -> None:
    cj = {"background_setting": "kitchen", "fps": 5}
    selected = _select_caption({CAPTION_JSON_KEY: cj})
    assert selected == (CAPTION_JSON_KEY, '{"background_setting": "kitchen", "fps": 5}', True)


def test_caption_json_priority_over_dense_and_preserialized_string() -> None:
    selected = _select_caption({CAPTION_JSON_KEY: '{"a": 1}  ', "caption": "dense backup"})
    assert selected == (CAPTION_JSON_KEY, '{"a": 1}', True)


def test_dense_captions_get_one_terminal_period_and_keep_their_priority() -> None:
    assert _select_caption({"caption": "a robot arm moves"}) == ("caption", "a robot arm moves.", False)
    assert _select_caption({"caption": "ends with period."})[1] == "ends with period."
    key, _, used_json = _select_caption({"qwen3_32b_rewrite-dense": "x", "caption": "y"})
    assert key == "qwen3_32b_rewrite-dense" and used_json is False


def test_weighted_style_fallback_and_unknown_window() -> None:
    key, text, used_json = _select_caption({"qwen3_235b_dense": "some dense caption"})
    assert key == "qwen3_235b_dense" and used_json is False and text.endswith(".")
    assert _select_caption({"start_frame": 0, "end_frame": 84}) is None
