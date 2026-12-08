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

"""Source-level RF-028 surface checks; tensor behavior has separate CPU tests."""

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
PIPELINE = Path(__file__).with_name("pipeline.py")


def _method(name: str) -> ast.FunctionDef:
    return next(
        node
        for node in ast.walk(ast.parse(PIPELINE.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def test_composition_signature_matches_the_anchored_port() -> None:
    method = _method("get_data_and_condition")
    assert [arg.arg for arg in method.args.args] == [
        "self",
        "data_batch",
        "vision_condition_indexes",
        "retain_raw_state_vision",
        "balance_vae_encode",
    ]
    assert [ast.literal_eval(value) for value in method.args.defaults] == [None, True, False]


def test_prefix_encode_receives_the_original_arguments_at_the_original_position() -> None:
    # Main T (fc6146a86d3) routes the vision encode through _encode_sensor_x0_tokens, which also takes the LiDAR
    # stream, and dropped frames_per_vision_item (66669f8a8f7).
    body = _method("get_data_and_condition").body
    encode_index = next(
        index
        for index, node in enumerate(body)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "_encode_sensor_x0_tokens"
    )
    call = body[encode_index].value
    assert [ast.unparse(arg) for arg in call.args] == [
        "raw_state_vision",
        "num_vision_items_per_sample",
        "vision_condition_indexes",
        "num_views_per_vision_item",
        "raw_state_lidar",
    ]
    # Sync 5 (673ce7641df, tracked change) adds the per-item SR tokenizer routes, as the legacy call does.
    assert [(arg.arg, ast.unparse(arg.value)) for arg in call.keywords] == [
        ("balance_vae_encode", "balance_vae_encode"),
        ("vision_tokenizer_resolutions", "vision_tokenizer_resolutions"),
    ]
    assert ast.unparse(body[encode_index + 1]) == "frame_size = data_batch.get('image_size', None)"


def test_prefix_encode_retains_the_source_gradient_guard() -> None:
    # Main T moved the prefix path into _encode_vision_x0_tokens_prefix (66669f8a8f7).
    guards = [
        node
        for node in ast.walk(_method("_encode_vision_x0_tokens_prefix"))
        if isinstance(node, ast.If) and ast.unparse(node.test) == "torch.is_grad_enabled()"
    ]
    assert len(guards) == 1
    assert isinstance(guards[0].body[0], ast.Raise)
