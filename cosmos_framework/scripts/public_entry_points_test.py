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

"""The public repository's documented ``python -m cosmos_framework.scripts.<name>`` entry points still resolve."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from cosmos_framework import scripts as _scripts

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_PACKAGE = _scripts.__name__.rsplit(".", 1)[0]

# Documented name -> module (relative to the framework package) that implements it.
_FORWARDED = {
    "caption_from_video": "tools.data.sft.caption_from_video",
    "captions_to_sft_jsonl": "tools.data.sft.captions_to_sft_jsonl",
    "curator_to_sft_jsonl": "tools.data.sft.curator_to_sft_jsonl",
    "multiview_collage": "tools.multiview_auto.multiview_collage",
    "prepare_student_config": "tools.export.prepare_student_config",
    "upsample_prompts": "inference.services.upsample_prompts",
}


@pytest.mark.parametrize(("name", "target"), sorted(_FORWARDED.items()))
def test_documented_entry_point_forwards_to_its_implementation(name: str, target: str) -> None:
    spec = importlib.util.find_spec(f"{_PACKAGE}.scripts.{name}")
    assert spec is not None and spec.origin is not None
    forwarded = re.findall(r'run_module\(\s*"([^"]+)"', Path(spec.origin).read_text())
    assert forwarded == [f"{_PACKAGE}.{target}"]
    assert importlib.util.find_spec(forwarded[0]) is not None
