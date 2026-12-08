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

"""Regression coverage for requested output precision and fail-before-write metadata."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from cosmos_framework.tools.export import hf_snapshot
from cosmos_framework.tools.export.hf_snapshot_test import (
    STUDENT_DOCUMENT,
    _read_transformer,
    _write_base_snapshot,
    _write_dcp,
    _write_flat_export,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_requested_float_storage_dtype_is_independent_of_base_storage(tmp_path: Path, dtype: torch.dtype) -> None:
    original = _write_dcp(tmp_path / "dcp")
    _write_base_snapshot(tmp_path / "base")
    summary = hf_snapshot.export_snapshot(
        checkpoint_path=tmp_path / "dcp", base_snapshot=tmp_path / "base", output=tmp_path / "out", dtype=dtype
    )
    exported = _read_transformer(tmp_path / "out")
    assert exported["norm.weight"].dtype == dtype
    assert torch.equal(exported["norm.weight"], original["language_model.model.norm.weight"].to(dtype))
    # The declared floating precision must not convert integer model state.
    assert exported["layers.0.mlp.gate_proj.weight"].dtype == torch.int64
    assert summary["dtype"] == str(dtype).removeprefix("torch.")


@pytest.mark.parametrize("defect", ["sample_type", "zero_timesteps"])
def test_invalid_document_is_rejected_before_any_snapshot_files(tmp_path: Path, defect: str) -> None:
    document = deepcopy(STUDENT_DOCUMENT)
    if defect == "sample_type":
        document["config"]["fixed_step_sampler_config"]["sample_type"] = "unsupported"
    else:
        document["config"]["rectified_flow_inference_config"]["num_train_timesteps"] = 0
    _write_flat_export(tmp_path / "flat", document=document)
    _write_base_snapshot(tmp_path / "base")
    output = tmp_path / "out"
    with pytest.raises((hf_snapshot.ExportError, ValueError, ZeroDivisionError)):
        hf_snapshot.export_snapshot(checkpoint_path=tmp_path / "flat", base_snapshot=tmp_path / "base", output=output)
    assert not output.exists() or not any(output.iterdir())
