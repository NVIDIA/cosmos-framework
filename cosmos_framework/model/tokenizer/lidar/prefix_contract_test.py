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

"""The LiDAR prefix tokenizer contract (review tracked change item 5): one owner for the two invariants, consumed by the admission
and the preparation layers without either importing the other."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from cosmos_framework.model.tokenizer.lidar import prefix_contract

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_the_check_names_legacys_two_facts() -> None:
    with pytest.raises(ValueError, match="temporally causal LiDAR tokenizer"):
        prefix_contract.check_prefix_tokenizer(None)
    with pytest.raises(ValueError, match="temporally causal LiDAR tokenizer"):
        prefix_contract.check_prefix_tokenizer(SimpleNamespace(is_causal=False, temporal_compression_factor=1))
    with pytest.raises(ValueError, match="temporal compression factor 1"):
        prefix_contract.check_prefix_tokenizer(SimpleNamespace(is_causal=True, temporal_compression_factor=2))
    prefix_contract.check_prefix_tokenizer(SimpleNamespace(is_causal=True, temporal_compression_factor=1))


def test_both_layers_consume_the_contract_and_the_prep_arm_imports_no_admission_module() -> None:
    """``ar_lidar_inputs`` (Pipeline-side preparation) must import without ``inference.preprocessing.lidar_prefix`` (the
    request/admission + I/O layer) and without the frozen roots; both layers read the same texts."""
    script = """
import importlib.abc, sys

BLOCKED = ("cosmos_framework.inference.preprocessing.lidar_prefix", "projects.cosmos3.cosmos3", "cosmos3")

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in BLOCKED or any(fullname.startswith(b + ".") for b in BLOCKED):
            raise ModuleNotFoundError(f"blocked import: {fullname}", name=fullname)

sys.meta_path.insert(0, Blocker())
from cosmos_framework.trainer.pipelines.interactive import ar_lidar_inputs
from cosmos_framework.model.tokenizer.lidar import prefix_contract
assert ar_lidar_inputs.check_prefix_tokenizer is prefix_contract.check_prefix_tokenizer
assert "cosmos_framework.inference.preprocessing.lidar_prefix" not in sys.modules
print("prep arm isolated")
"""
    result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "prep arm isolated" in result.stdout
    from cosmos_framework.inference.preprocessing import lidar_prefix

    assert lidar_prefix.TEMPORAL_COMPRESSION_TEXT is prefix_contract.TEMPORAL_COMPRESSION_TEXT
    assert lidar_prefix.CAUSAL_TOKENIZER_TEXT is prefix_contract.CAUSAL_TOKENIZER_TEXT
