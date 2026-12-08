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

"""Truncation keeps a prefix that still trains something; with drop_without_training_target an empty prefix drops."""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.datasets.generator.augmentors.reasoner.filter_seq_length import FilterSeqLength

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_PROCESSOR = SimpleNamespace(image_token_id=15, video_token_id=16)  # no media token in the samples below


def _sample(labels: list[int]) -> dict:
    return {
        "__key__": "text-tail",
        "__url__": SimpleNamespace(root="root", path="path"),
        "input_ids": torch.tensor([11, 12, 13, 14, 17, 18]),
        "attention_mask": torch.ones(6, dtype=torch.bool),
        "labels": torch.tensor(labels),
    }


def test_truncation_keeps_a_prefix_with_a_target_and_drops_an_empty_one_when_asked() -> None:
    lenient = FilterSeqLength(max_token_length=4, processor=_PROCESSOR)

    kept = lenient(_sample([-100, -100, 13, -100, 17, 18]))  # the answer at position 2 survives the cut
    assert kept is not None and kept["input_ids"].tolist() == [11, 12, 13, 14] and kept["labels"].tolist()[2] == 13
    # Default: the previous behaviour, so existing runs and their packing catalogs are unchanged.
    assert lenient(_sample([-100, -100, -100, -100, 17, 18]))["labels"].tolist() == [-100, -100, -100, -100]

    strict = FilterSeqLength(max_token_length=4, processor=_PROCESSOR, drop_without_training_target=True)
    assert strict(_sample([-100, -100, -100, -100, 17, 18])) is None  # every target sat beyond the cut
    assert strict(_sample([-100, -100, 13, -100, 17, 18])) is not None


def test_dropping_over_length_rows_is_unchanged_by_the_target_check() -> None:
    strict_drop = FilterSeqLength(
        max_token_length=4, processor=_PROCESSOR, drop_over_max_length=True, drop_without_training_target=True
    )
    assert strict_drop(_sample([-100, -100, 13, -100, 17, 18])) is None  # over-length rows drop whole, as before
