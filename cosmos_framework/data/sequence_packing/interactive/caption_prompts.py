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

from typing import Any

from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.datasets.generator.augmentors.text_tokenizer import TEXT_SYSTEM_PROMPT_KEY


def resolve_text_system_prompt(data_batch: dict[str, Any]) -> Any:
    """Read tokenizer metadata, falling back to the legacy key only when absent."""
    return data_batch.get(TEXT_SYSTEM_PROMPT_KEY, data_batch.get("system_prompt"))


def caption_system_prompts(sequence_plans: list[SequencePlan], data_batch: dict[str, Any]) -> list[str | None]:
    """Expand exact per-sample tokenizer prompts over the packed caption slots."""
    value = resolve_text_system_prompt(data_batch)
    if value is None or isinstance(value, str):
        prompts = [value] * len(sequence_plans)
    elif isinstance(value, (list, tuple)):
        if len(value) != len(sequence_plans):
            raise ValueError("Tokenizer system prompts must have one entry per sample.")
        prompts = list(value)
    else:
        raise TypeError("Tokenizer system prompts must be strings or a per-sample sequence.")
    if any(prompt is not None and not isinstance(prompt, str) for prompt in prompts):
        raise TypeError("Each tokenizer system prompt must be a string or None.")
    return [
        prompt
        for plan, prompt in zip(sequence_plans, prompts)
        for _ in range(len(plan.text_view_ids) if plan.text_view_ids is not None else 1)
    ]
