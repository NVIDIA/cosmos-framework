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

import random
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.data.augmentors.deterministic_rng import DeterministicAugmentor
from cosmos_framework.datasets.generator.augmentors.reasoner.system_prompt import (
    DEFAULT_SYSTEM_PROMPT_POOL,
    GENERIC_SYSTEM_PROMPTS,
    SYSTEM_PROMPT_TOOLS_KEY,
    SystemPromptInjection,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    "content",
    [
        None,
        [],
        "",
        [{"type": "text", "text": ""}],
        " \n\t ",
        " \nYou are a helpful assistant.\t ",
        [
            {
                "type": "text",
                "text": "\nYou are a helpful and harmless assistant.\n\nYou are not allowed to use any tools. ",
            }
        ],
        *sorted(GENERIC_SYSTEM_PROMPTS),
    ],
)
@pytest.mark.parametrize("prob", [0.0, 1.0])
def test_generic_removal_and_insertion(content: Any, prob: float) -> None:
    qa = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]
    for original in ([{"role": "system", "content": content}, *deepcopy(qa)], deepcopy(qa)):
        before = random.getstate()
        result = SystemPromptInjection("Replacement", prob)({"conversation": original})
        assert result["conversation"] == ([{"role": "system", "content": "Replacement"}] if prob else []) + qa
        assert random.getstate() == before


@pytest.mark.parametrize("prob", [0.0, 0.5, 1.0])
@pytest.mark.parametrize(
    "content",
    [
        "Answer in JSON.",
        "Answer in JSON.\n/think",
        "<tools>search(q)</tools>\n\n/think",
        "Answer in JSON.\n/no_think",
        "You are a helpful assistant.\n/no_think",
        " Answer in JSON.\n ",
        [{"type": "text", "text": "# Tools: use search(q)"}],
        [{"type": "image", "image": "x.png"}],
    ],
)
def test_task_specific_systems_are_unchanged(content: Any, prob: float) -> None:
    data = {"conversation": [{"role": "system", "content": content}, {"role": "user", "content": "Question"}]}
    before = deepcopy(data)
    assert SystemPromptInjection("Replacement", prob)(data)["conversation"] == before["conversation"]


def test_mixed_system_messages_preserve_task_context() -> None:
    data = {
        "conversation": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "system", "content": "Labels: 0=cat, 1=dog."},
            {"role": "user", "content": "Classify this animal."},
        ]
    }
    assert SystemPromptInjection("Replacement", 0.0)(deepcopy(data))["conversation"] == data["conversation"]


@pytest.mark.parametrize("prob", [0.0, 1.0])
@pytest.mark.parametrize("system_index", [0, 1])
def test_tool_menu_survives_system_removal(prob: float, system_index: int) -> None:
    tools = [{"type": "function", "function": {"name": "search"}}]
    conversation: list[dict[str, Any]] = [{"role": "user", "content": "Search for a cube."}]
    conversation.insert(system_index, {"role": "system", "content": [], "tools": tools})
    result = SystemPromptInjection("Replacement", prob)({"conversation": conversation})
    assert result[SYSTEM_PROMPT_TOOLS_KEY] == tools
    assert all("tools" not in message for message in result["conversation"])
    assert [m["content"] for m in result["conversation"] if m["role"] == "user"] == ["Search for a cube."]


def test_fractional_probability_and_default_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    data = {"conversation": [{"role": "user", "content": "Q"}]}
    for draw, inserted in [(0.24, True), (0.25, False), (0.9, False)]:
        monkeypatch.setattr(random.Random, "random", lambda self, value=draw: value)
        result = SystemPromptInjection("Replacement", 0.25)(deepcopy(data))
        assert (result["conversation"][0]["role"] == "system") is inserted
    assert SystemPromptInjection(prob=1.0)(deepcopy(data))["conversation"][0]["content"] in DEFAULT_SYSTEM_PROMPT_POOL


def test_fixed_epoch_replays_prompt_insertion_and_preserves_rng() -> None:
    aug = DeterministicAugmentor(SystemPromptInjection("Replacement", 0.5), fixed_sample_epoch=0)
    outcomes: set[bool] = set()
    for i in range(32):
        data = {"__key__": str(i), "__url__": "dataset", "conversation": [{"role": "user", "content": "Q"}]}
        state = random.getstate()
        first = aug(deepcopy(data))["conversation"]
        assert aug({**deepcopy(data), "sample_epoch": 7})["conversation"] == first
        assert random.getstate() == state
        outcomes.add(first[0]["role"] == "system")
    assert outcomes == {False, True}


@pytest.mark.parametrize("prob", [-0.1, 1.1, float("nan")])
def test_invalid_probability_is_rejected(prob: float) -> None:
    with pytest.raises(ValueError, match="prob"):
        SystemPromptInjection("Replacement", prob)


@pytest.mark.parametrize(
    "content",
    [None, [], "You are a helpful assistant.", "Keep task-specific instructions.", "\n\n/think", "\n\n/no_think"],
)
def test_null_probability_is_exact_noop(content: Any) -> None:
    data = {"conversation": [{"role": "system", "content": content}, {"role": "user", "content": "Q"}]}
    before = deepcopy(data)
    state = random.getstate()
    assert SystemPromptInjection()(data) == before
    assert random.getstate() == state


@pytest.mark.parametrize(
    "content",
    [
        "\n\n/think",
        " \n/think\t ",
        [{"type": "text", "text": "\n\n/think"}],
        "\n\n/no_think",
        " \n/no_think\t ",
        [{"type": "text", "text": "\n\n/no_think"}],
    ],
)
@pytest.mark.parametrize("prob", [0.0, 1.0])
def test_standalone_thinking_switch_is_removed(content: Any, prob: float) -> None:
    qa = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
    data = {"conversation": [{"role": "system", "content": content}, *deepcopy(qa)]}
    output = SystemPromptInjection("You are a helpful assistant.", prob)(data)
    expected = ([{"role": "system", "content": "You are a helpful assistant."}] if prob else []) + qa
    assert output["conversation"] == expected


def test_default_pool_has_100_unique_general_prompts() -> None:
    assert len(DEFAULT_SYSTEM_PROMPT_POOL) == len(set(DEFAULT_SYSTEM_PROMPT_POOL)) == 100
    assert all(text.strip() == text and text for text in DEFAULT_SYSTEM_PROMPT_POOL)


def test_pool_draw_occurs_only_after_insertion_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    data = {"conversation": [{"role": "user", "content": "Q"}]}
    calls: list[tuple[str, ...]] = []

    def choose(rng: random.Random, pool: tuple[str, ...]) -> str:
        calls.append(pool)
        return pool[-1]

    monkeypatch.setattr(random.Random, "choice", choose)
    monkeypatch.setattr(random.Random, "random", lambda self: 0.5)
    stage = SystemPromptInjection(prob=0.5)
    assert stage(deepcopy(data))["conversation"] == data["conversation"]
    assert not calls
    monkeypatch.setattr(random.Random, "random", lambda self: 0.49)
    output = stage(deepcopy(data))["conversation"]
    assert output[0] == {"role": "system", "content": DEFAULT_SYSTEM_PROMPT_POOL[-1]}
    assert calls == [DEFAULT_SYSTEM_PROMPT_POOL]


@pytest.mark.parametrize("prob", [None, 0.0])
def test_pool_never_draws_when_disabled(prob: float | None, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected() -> float:
        raise AssertionError("Disabled injection consumed randomness")

    monkeypatch.setattr(random, "getrandbits", unexpected)
    data = {"conversation": [{"role": "user", "content": "Q"}]}
    assert SystemPromptInjection(prob=prob)(data)["conversation"] == data["conversation"]


def test_pool_replays_at_fixed_epoch_and_preserves_rng() -> None:
    stage = DeterministicAugmentor(SystemPromptInjection(prob=0.5), fixed_sample_epoch=0)
    choices: set[str] = set()
    for index in range(128):
        data = {"__key__": str(index), "__url__": "dataset", "conversation": [{"role": "user", "content": "Q"}]}
        state = random.getstate()
        first = stage(deepcopy(data))["conversation"]
        assert stage({**deepcopy(data), "sample_epoch": 99})["conversation"] == first
        assert random.getstate() == state
        if first[0]["role"] == "system":
            choices.add(first[0]["content"])
    assert len(choices) > 1
    assert choices <= set(DEFAULT_SYSTEM_PROMPT_POOL)


def test_opt_in_rejects_legacy_strip() -> None:
    with pytest.raises(ValueError, match="strip_original_system_prompt=False"):
        SystemPromptInjection(prob=0.5, strip_original_system_prompt=True)


def test_prompt_insertion_draw_is_independent_of_other_pinned_stages() -> None:
    from cosmos_framework.datasets.generator.augmentors.reasoner.prompt_format import PromptFormat
    from cosmos_framework.datasets.generator.augmentors.reasoner.shuffle_text_media_order import (
        ShuffleTextMediaOrder,
    )

    format_prompt = DeterministicAugmentor(PromptFormat(strip_thinking_prob=0.5), fixed_sample_epoch=0)
    shuffle = DeterministicAugmentor(ShuffleTextMediaOrder(shuffle_ratio=0.5), fixed_sample_epoch=0)
    inject = DeterministicAugmentor(SystemPromptInjection(prob=0.5), fixed_sample_epoch=0)
    thinking_outcomes: set[tuple[bool, bool]] = set()
    shuffle_outcomes: set[tuple[bool, bool]] = set()
    for index in range(128):
        sample = {
            "__key__": str(index),
            "__url__": SimpleNamespace(root="dataset", path="source"),
            "texts": [
                {"role": "user", "content": [{"type": "image", "image": "x"}, {"type": "text", "text": "Q"}]},
                {"role": "assistant", "content": "<think>reasoning</think>A"},
            ],
        }
        result = format_prompt(sample)
        assert result is not None
        result = shuffle(result)
        assert result is not None
        result = inject(result)
        assert result is not None
        conversation = result["conversation"]
        inserted = conversation[0]["role"] == "system"
        user, assistant = conversation[-2:]
        thinking_outcomes.add((inserted, "reasoning" in assistant["content"][0]["text"]))
        shuffle_outcomes.add((inserted, user["content"][0]["type"] == "text"))

    assert len(thinking_outcomes) == len(shuffle_outcomes) == 4
