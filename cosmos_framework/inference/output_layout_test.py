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
"""Tests for :mod:`inference.output_layout`: which directory holds a sample's output."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cosmos_framework.inference.output_layout import (
    SAMPLE_RECEIPT,
    is_output_index_dir,
    output_dirs,
    single_output_dir,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _write_output(directory: Path, name: str) -> Path:
    """What the inferencer leaves in a directory it writes a sample to: the receipt and the media."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / SAMPLE_RECEIPT).write_text(json.dumps({"name": name, "output_dir": str(directory)}))
    (directory / "vision.mp4").touch()
    return directory


def test_single_output_dir_is_the_sample_directory(tmp_path):
    sample_dir = _write_output(tmp_path / "demo", "demo")
    assert single_output_dir(sample_dir) == sample_dir
    assert output_dirs(sample_dir) == [sample_dir]


def test_single_output_dir_reads_the_earlier_indexed_layout(tmp_path):
    sample_dir = tmp_path / "demo"
    indexed = _write_output(sample_dir / "0", "demo")
    assert single_output_dir(sample_dir) == indexed


def test_single_output_dir_prefers_the_fresh_result_over_a_leftover_index(tmp_path):
    """A rerun into a directory an earlier run used: the new result is in <name>/, the stale one stays in <name>/0/."""
    sample_dir = tmp_path / "demo"
    _write_output(sample_dir / "0", "demo")
    _write_output(sample_dir, "demo")
    assert single_output_dir(sample_dir) == sample_dir


def test_single_output_dir_of_a_directory_not_written_yet(tmp_path):
    assert single_output_dir(tmp_path / "missing") == tmp_path / "missing"


def test_output_index_dir_by_receipt(tmp_path):
    numeric_sample = _write_output(tmp_path / "t2v" / "123", "123")
    grouped_numeric_sample = _write_output(tmp_path / "out" / "t2v" / "7", "t2v/7")
    output = _write_output(tmp_path / "t2v" / "clip" / "1", "clip")
    assert not is_output_index_dir(numeric_sample)
    assert not is_output_index_dir(grouped_numeric_sample)
    assert is_output_index_dir(output)
    assert not is_output_index_dir(output.parent)


def test_output_index_dir_without_a_receipt_keeps_the_index_reading(tmp_path):
    bare = tmp_path / "clip" / "0"
    bare.mkdir(parents=True)
    assert is_output_index_dir(bare)
    (bare / SAMPLE_RECEIPT).write_text("not json")
    assert is_output_index_dir(bare)
    (bare / SAMPLE_RECEIPT).write_text(json.dumps({"seed": 1}))
    assert is_output_index_dir(bare)
