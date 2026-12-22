# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A lone UTF-16 surrogate in decoded JSON becomes U+FFFD; complete pairs and all other values are kept."""

from __future__ import annotations

import json

import pytest

from cosmos_framework.posttrain.utils.unicode import scalar_text

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("escaped", "expected"),
    [
        # A low half alone, as the model emitted it in a Bash command.
        pytest.param("\\udf3c", "\ufffd", id="low_half"),
        pytest.param("\\ud83c", "\ufffd", id="high_half"),
        pytest.param("\\udf3c\\ud83c", "\ufffd\ufffd", id="reversed_halves"),  # wrong order is no pair
        pytest.param("\\ud83c\\ud83c\\udf3c", "\ufffd\U0001f33c", id="extra_high_half_before_pair"),
        pytest.param("\\ud83c\\udf3c", "\U0001f33c", id="complete_pair"),  # a pair is its character
        pytest.param("plain é 中", "plain é 中", id="no_surrogate"),
    ],
)
def test_a_lone_surrogate_becomes_the_replacement_character(escaped: str, expected: str) -> None:
    decoded = json.loads(f'"{escaped}"')
    clean = scalar_text(decoded)
    assert clean == expected
    assert clean.encode("utf-8").decode("utf-8") == expected


def test_every_string_of_a_json_value_is_cleaned_and_nothing_else_changes() -> None:
    value = json.loads('{"steps": [{"message": "a\\udf3c", "\\udf3ckey": [1, 2.5, true, null]}], "n": 3}')
    assert scalar_text(value) == {"steps": [{"message": "a\ufffd", "\ufffdkey": [1, 2.5, True, None]}], "n": 3}
    clean = {"steps": [{"message": "ok"}], "n": 3}
    assert scalar_text(clean) == clean


@pytest.mark.parametrize(
    ("escaped", "expected"),
    [
        pytest.param('{"\\udf3c": 1, "\\ufffd": 2}', {"\ufffd#2": 1, "\ufffd": 2}, id="repaired_key_first"),
        pytest.param('{"\\ufffd": 2, "\\udf3c": 1}', {"\ufffd": 2, "\ufffd#2": 1}, id="valid_key_first"),
        pytest.param(
            '{"\\udf3c": 1, "\\ud83c": 3, "\\ufffd#2": 2}',
            {"\ufffd": 1, "\ufffd#3": 3, "\ufffd#2": 2},
            id="suffix_already_taken",
        ),
    ],
)
def test_keys_that_repair_to_one_name_keep_every_field(escaped: str, expected: dict) -> None:
    # A valid key keeps its name; a repaired key that collides takes the first free suffix, in input order.
    clean = scalar_text(json.loads(escaped))
    assert clean == expected and list(clean) == list(expected)
