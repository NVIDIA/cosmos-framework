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


import pytest
import torch
from torch import nn

from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.runtime.transforms.quantization import apply_quantization_inplace


class TinyLinearModel(nn.Module):
    selected: nn.Linear
    unselected: nn.Linear

    def __init__(self, device: torch.device | str = "cuda") -> None:
        super().__init__()
        self.selected = nn.Linear(16, 16, bias=False, device=device, dtype=torch.bfloat16)
        self.unselected = nn.Linear(16, 16, bias=False, device=device, dtype=torch.bfloat16)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # inputs: [B,D], returns: [B,D]
        return self.selected(inputs) + self.unselected(inputs)  # [B,D]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("include_regex", "exclude_regex", "error_match"),
    [
        pytest.param(["["], [], r"Invalid include_regex pattern '\['", id="invalid-include-regex"),
        pytest.param([], ["["], r"Invalid exclude_regex pattern '\['", id="invalid-exclude-regex"),
        pytest.param([r"^missing$"], [], r"No nn\.Linear modules matched", id="zero-match"),
    ],
)
def test_apply_quantization_inplace_rejects_no_valid_selection_without_mutation(
    include_regex: list[str], exclude_regex: list[str], error_match: str
) -> None:
    model = nn.Sequential(nn.Linear(2, 2, bias=False))
    original_weight = model[0].weight
    original_values = original_weight.detach().clone()  # [Dout,Din]
    config = QuantizationConfig(method="fp8", include_regex=include_regex, exclude_regex=exclude_regex)

    with pytest.raises(ValueError, match=error_match):
        apply_quantization_inplace(model, config)

    assert model[0].weight is original_weight
    assert type(model[0].weight) is torch.nn.Parameter
    assert torch.equal(model[0].weight, original_values)


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.parametrize("fp8_granularity", ["per_row", "per_tensor"])
def test_apply_quantization_inplace_selects_fp8_linear_through_compile_wrapper(fp8_granularity: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires an Ada or newer GPU")
    pytest.importorskip("torchao")

    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.model = nn.Module()
    layer = TinyLinearModel().eval()
    model.language_model.model.layers = nn.ModuleList([torch.compile(layer)])
    config = QuantizationConfig(
        method="fp8",
        fp8_granularity=fp8_granularity,
        include_regex=[r"language_model\.model\.layers\.0\.selected$"],
    )

    matched_fqns = apply_quantization_inplace(model, config)
    inputs = torch.randn((2, 16), device="cuda", dtype=torch.bfloat16)  # [B,D]
    output = layer(inputs)  # [B,D]

    assert matched_fqns == ["language_model.model.layers.0._orig_mod.selected"]
    assert type(layer.selected.weight).__name__ == "Float8Tensor"
    assert type(layer.unselected.weight) is torch.nn.Parameter
    assert layer.unselected.weight.dtype == torch.bfloat16
    assert output.shape == inputs.shape
    assert torch.isfinite(output).all()


@pytest.mark.L0
@pytest.mark.GPU
def test_apply_quantization_inplace_rejects_already_quantized_target_before_mutation() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires a Blackwell GPU")
    pytest.importorskip("torchao")

    model = TinyLinearModel().eval()
    remaining_weight = model.unselected.weight
    remaining_values = remaining_weight.detach().clone()  # [Dout,Din]
    first_config = QuantizationConfig(method="fp8", include_regex=[r"^selected$"])
    second_config = QuantizationConfig(method="fp8", include_regex=[r"^(selected|unselected)$"])

    apply_quantization_inplace(model, first_config)
    assert type(model.selected.weight).__name__ == "Float8Tensor"

    with pytest.raises(ValueError, match=r"already quantized: selected"):
        apply_quantization_inplace(model, second_config)

    assert model.unselected.weight is remaining_weight
    assert type(model.unselected.weight) is torch.nn.Parameter
    assert model.unselected.weight.dtype == torch.bfloat16
    assert torch.equal(model.unselected.weight, remaining_values)
