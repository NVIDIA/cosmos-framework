# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Keep prompt, answer and reasoning numbers consistent across template modes."""

import importlib
from types import SimpleNamespace

import pytest

from cosmos_framework.datasets.generator.augmentors.reasoner.prompt_format import PromptFormat

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("family", ["generator.augmentors.reasoner", "reasoner.augmentors"])
@pytest.mark.parametrize("template", [None, "custom.jinja"])
def test_floating_numbers_include_separate_and_merged_reasoning(family: str, template: str | None) -> None:
    sample = PromptFormat(chat_template_path=template)(
        {
            "texts": [
                {"role": "user", "content": "The first distance is 1.23456 m."},
                {"role": "assistant", "content": "2.34567 m", "reasoning_content": "From 1.23456 to 2.34567 m."},
            ]
        }
    )
    assert sample is not None
    sample["__url__"] = SimpleNamespace(root="3d_grounding_av")
    module = importlib.import_module(f"cosmos_framework.datasets.{family}.floating_number_format")
    augmentor = module.FloatingNumberFormat(urls_needs_format=["3d_grounding_av"])
    assert augmentor(sample) is sample
    assert sample["conversation"][0]["content"][0]["text"] == "The first distance is 1.23 m."
    assistant = sample["conversation"][-1]
    if template:
        assert assistant["content"] == "2.35 m"
        assert assistant["reasoning_content"] == "From 1.23 to 2.35 m."
    else:
        assert assistant["content"] == "<think>\nFrom 1.23 to 2.35 m.\n</think>\n\n2.35 m"
