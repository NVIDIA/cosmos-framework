# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Every frame size the Generator can output must fit the TensorRT guardrail profiles.

The engine classes import torch and the runtime's Triton stack, so their PROFILE
literals are read from the source instead; the check then also runs on the CPU gate.
"""

import ast
from pathlib import Path

import pytest

from cosmos3_serving.generator.schemas import SUPPORTED_RESOLUTIONS
from cosmos3_serving.generator.schemas.droid import POLICY_DROID_IMAGE_HEIGHT, POLICY_DROID_IMAGE_WIDTH

TRT = Path(__file__).resolve().parents[2] / "cosmos3_serving/generator/runtime/guardrails/trt.py"


def _profile(class_name: str):
    """(min, opt, max) shapes of ``class_name.PROFILE``."""
    filename = TRT.name
    tree = ast.parse(TRT.read_text())
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == class_name)
    names = {}
    for node in cls.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            value = compile(ast.Expression(node.value), filename, "eval")
            names[node.targets[0].id] = eval(value, {}, dict(names))
    return names["PROFILE"]


def _output_sizes():
    sizes = dict(SUPPORTED_RESOLUTIONS)
    sizes["droid"] = (POLICY_DROID_IMAGE_WIDTH, POLICY_DROID_IMAGE_HEIGHT)
    return sizes


@pytest.mark.parametrize("key,size", _output_sizes().items())
def test_every_output_size_fits_the_face_engine_profile(key, size):
    width, height = size
    low, _opt, high = _profile("TrtFaceDetector")
    # NHWC: batch, height, width, channels.
    assert low[1] <= height <= high[1], f"{key}: height {height} outside {low[1]}..{high[1]}"
    assert low[2] <= width <= high[2], f"{key}: width {width} outside {low[2]}..{high[2]}"


def test_siglip_engine_input_does_not_depend_on_the_output_size():
    low, opt, high = _profile("TrtSiglip")
    assert low[1:] == opt[1:] == high[1:] == (3, 384, 384)
    assert low[0] == 1 and high[0] >= opt[0] >= 1


def test_face_engine_batch_range_is_usable():
    low, opt, high = _profile("TrtFaceDetector")
    assert low[0] == 1 and opt[0] == high[0] and low[3] == opt[3] == high[3] == 3
