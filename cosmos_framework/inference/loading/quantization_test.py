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

"""Published FP8 bytes/scales survive meta materialization without requantization."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from cosmos_framework.checkpoint.formats.diffusers import load_diffusers_weights
from cosmos_framework.checkpoint.formats.diffusers_test import _fp8_fixture
from cosmos_framework.inference.loading.quantization import (
    finalize_published_quantization,
    prepare_published_quantization,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_published_fp8_preserves_bytes_scales_and_compute_dtype(tmp_path: Path) -> None:
    model, snapshot, tensors = _fp8_fixture(tmp_path)
    assert prepare_published_quantization(model, snapshot) == ("language_model.lm_head",)
    module = model.language_model.lm_head
    assert module.weight.is_meta
    assert module.weight.dtype == torch.bfloat16
    assert module.weight.qdata.dtype == torch.float8_e4m3fn
    assert module._modelopt_high_precision_dtype == torch.bfloat16
    assert module._mixed_precision_path == "reasoner"
    model.to_empty(device="cpu")
    parameter = module.weight
    scale = parameter.scale
    with pytest.raises(ValueError, match="Load every"):
        finalize_published_quantization(model, snapshot)
    load_diffusers_weights(model, snapshot)
    finalize_published_quantization(model, snapshot)
    assert module.weight is parameter
    assert module.weight.scale is scale
    assert module.weight.dtype == torch.bfloat16
    assert module.weight.qdata.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(module.weight.qdata.view(torch.uint8), tensors["lm_head.weight"].view(torch.uint8))
    torch.testing.assert_close(module.weight.scale, torch.tensor([[0.25]]))
    torch.testing.assert_close(module.weight.act_quant_scale, torch.tensor([[0.5]]))
    torch.testing.assert_close(model.vae2llm.weight, tensors["proj_in.weight"])
    torch.testing.assert_close(model.vae2llm.bias, tensors["proj_in.bias"])
    assert not module.weight.requires_grad


@pytest.mark.parametrize("failure", ["degree", "materialized", "compute_dtype", "bad_scale"])
def test_preparation_rejections_do_not_replace_modules(tmp_path: Path, failure: str) -> None:
    model, snapshot, _ = _fp8_fixture(tmp_path)
    original = model.language_model.lm_head
    if failure == "materialized":
        model.to_empty(device="cpu")
    elif failure == "compute_dtype":
        model.float()
    elif failure == "bad_scale":
        del snapshot.weight_map["lm_head.input_scale"]
    with pytest.raises(ValueError):
        prepare_published_quantization(model, snapshot, dp_shard_size=0 if failure == "degree" else 1)
    assert model.language_model.lm_head is original


def test_ordinary_publication_quantization_is_noop(tmp_path: Path) -> None:
    model, snapshot, _ = _fp8_fixture(tmp_path)
    (tmp_path / "hf_quant_config.json").unlink()
    original = model.language_model.lm_head
    assert prepare_published_quantization(model, snapshot, dp_shard_size=2) == ()
    assert finalize_published_quantization(model, snapshot) == ()
    assert model.language_model.lm_head is original


def test_missing_torchao_fails_before_preparation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, snapshot, _ = _fp8_fixture(tmp_path)
    original = model.language_model.lm_head
    monkeypatch.setitem(sys.modules, "torchao.float8.inference", None)
    with pytest.raises(ModuleNotFoundError, match="torchao"):
        prepare_published_quantization(model, snapshot)
    assert model.language_model.lm_head is original
    assert all(parameter.is_meta for parameter in model.parameters())
