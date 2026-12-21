# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Test prompt normalization without importing the GPU serving runtime."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Result(NamedTuple):
    prompt_ids: list[int]


class _Items:
    def __init__(self, audio: int, video: int) -> None:
        self.counts: dict[str, int] = {"audio": audio, "video": video}

    def get_count(self, modality: str, strict: bool = False) -> int:
        return self.counts[modality]


class _Parent:
    def _maybe_apply_prompt_updates(self, mm_items: _Items, mm_res: _Result) -> tuple[list[int], dict[str, object]]:
        return mm_res.prompt_ids, {}


@pytest.fixture
def processor() -> Any:
    # Compile the real override in a small parent that records its delegated
    # prompt. This isolates normalization from vLLM imports and GPU setup.
    tree = ast.parse(Path(__file__).with_name("model.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AudioMultiModalProcessor")
    method = next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_maybe_apply_prompt_updates"
    )
    tree = ast.parse("from __future__ import annotations\nclass Processor(Parent):\n    pass\n")
    processor_class = tree.body[1]
    assert isinstance(processor_class, ast.ClassDef)
    processor_class.body = [method]
    namespace: dict[str, Any] = {"Parent": _Parent}
    exec(compile(ast.fix_missing_locations(tree), "model.py", "exec"), namespace)
    instance = namespace["Processor"]()
    config = SimpleNamespace(cosmos_audio={"token_ids": [11, 12, 13]}, video_token_id=22, vision_end_token_id=23)
    instance.info = SimpleNamespace(get_hf_config=lambda: config)
    return instance


@pytest.mark.parametrize(
    ("prompt", "audio", "video", "expected"),
    [
        ([11, 12, 13, 1], 1, 0, [11, 12, 13, 1]),
        ([21, 22, 23, 1], 0, 1, [21, 22, 23, 1]),
        ([21, 22, 23, 11, 12, 13, 1], 1, 1, [21, 22, 23, 11, 12, 13, 1]),
        ([21, 22, 23, 1], 1, 1, [21, 22, 23, 11, 12, 13, 1]),
        ([21, 24, 23, 21, 22, 23, 1], 1, 1, [21, 24, 23, 21, 22, 23, 11, 12, 13, 1]),
        (
            [21, 22, 23, 11, 12, 13, 21, 22, 23, 1],
            3,
            2,
            [21, 22, 23, 11, 12, 13, 11, 12, 13, 21, 22, 23, 11, 12, 13, 1],
        ),
    ],
)
def test_video_audio_prompt_spans(
    processor: Any, prompt: list[int], audio: int, video: int, expected: list[int]
) -> None:
    original = list(prompt)
    result, _ = processor._maybe_apply_prompt_updates(_Items(audio, video), _Result(prompt))
    assert result == expected
    assert prompt == original  # Cached processor results must not be mutated.
    assert result.count(12) == audio
