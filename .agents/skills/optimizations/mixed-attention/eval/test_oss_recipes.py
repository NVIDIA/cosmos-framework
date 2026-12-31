# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Verify the bundled Framework OSS mixed-attention recipes load cleanly."""

import importlib.metadata
import json
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
OSS_RECIPES = (
    REPO / "nim/cosmos3_serving/configs/attention/nano_sparse60_flash_attn.json",
    REPO / "nim/cosmos3_serving/configs/attention/nano_sparse60_sage_attn.json",
)


def pinned_vllm_omni_version() -> str:
    dockerfile = (REPO / "nim/engine-base/Dockerfile").read_text(encoding="utf-8")
    match = re.search(r'^ARG VLLM_OMNI_VERSION="([^"]+)"$', dockerfile, re.MULTILINE)
    assert match is not None, "VLLM_OMNI_VERSION not found in nim/engine-base/Dockerfile"
    return match.group(1)


class OssRecipeLoadTest(unittest.TestCase):
    def test_oss_recipes_are_valid_json(self):
        for path in OSS_RECIPES:
            recipe = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("additional_schedules", recipe)
            self.assertIn("dense", recipe["layouts"])
            self.assertIn("mixed60", recipe["layouts"])
            self.assertIn("schedule", recipe)

    def test_vllm_omni_loads_oss_recipes(self):
        try:
            from vllm_omni.diffusion.data import parse_attention_config
        except ImportError:
            self.skipTest("vllm-omni is not installed; run inside the Framework OSS image")
        self.assertEqual(importlib.metadata.version("vllm-omni"), pinned_vllm_omni_version())
        for path in OSS_RECIPES:
            recipe = json.loads(path.read_text(encoding="utf-8"))
            parse_attention_config({**recipe, "small_request": {"below_tokens": 6144, "layout": "dense"}})


if __name__ == "__main__":
    unittest.main()
