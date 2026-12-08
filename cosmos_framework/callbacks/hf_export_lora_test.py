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


"""Keep public dense-export fixes working with the internal training callback."""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.callbacks.hf_export import HFExportCallback
from cosmos_framework.runtime.transforms.lora import LoraInjectedLinear

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_dense_export_merges_adapters_without_changing_live_weights(dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    layer = LoraInjectedLinear(torch.nn.Linear(4, 3, dtype=dtype), rank=2, alpha=4.0, adapter_dtype=torch.float32)
    layer.lora_A.weight.normal_(std=0.2)
    layer.lora_B.weight.normal_(std=0.2)
    network = torch.nn.Sequential(layer)
    before = {key: value.clone() for key, value in network.state_dict().items()}
    callback = HFExportCallback(dtype="float32")
    chunks, manifest, _ = callback._gather_weights(SimpleNamespace(model=SimpleNamespace(model=network)))
    dense = {key: value for chunk in chunks for key, value in chunk.items()}
    assert set(dense) == set(manifest) == {"0.weight", "0.bias"}
    expected = layer.weight.float() + 2.0 * (layer.lora_B.weight @ layer.lora_A.weight)
    torch.testing.assert_close(dense["0.weight"], expected, rtol=0, atol=0)
    for key, value in network.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    # A dense consumer can load the output without an adapter implementation.
    restored = torch.nn.Sequential(torch.nn.Linear(4, 3))
    restored.load_state_dict(dense)
    inputs = torch.randn(2, 4)
    torch.testing.assert_close(restored(inputs), torch.nn.functional.linear(inputs, expected, layer.bias.float()))
    layer.weight.add_(1)
    torch.testing.assert_close(dense["0.weight"], expected, rtol=0, atol=0)


@torch.no_grad()
def test_plain_cpu_export_owns_its_snapshot() -> None:
    network = torch.nn.Linear(4, 3)
    before = network.weight.clone()
    chunks, _, _ = HFExportCallback(dtype="float32")._gather_weights(
        SimpleNamespace(model=SimpleNamespace(model=network))
    )
    network.weight.add_(1)
    torch.testing.assert_close(chunks[0]["weight"], before, rtol=0, atol=0)


def test_shared_base_with_distinct_adapters_is_rejected() -> None:
    base = torch.nn.Linear(4, 3)
    network = torch.nn.ModuleList(
        [LoraInjectedLinear(base, rank=2, alpha=4.0), LoraInjectedLinear(base, rank=2, alpha=4.0)]
    )
    with pytest.raises(ValueError, match="ambiguous shared LoRA"):
        HFExportCallback(dtype="float32")._gather_weights(SimpleNamespace(model=SimpleNamespace(model=network)))
