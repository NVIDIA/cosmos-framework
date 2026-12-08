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

"""``default_rope_in_registry`` lends Transformers' registry the default RoPE for the block and takes it back."""

from types import SimpleNamespace

import pytest
import torch
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from cosmos_framework.model.reasoner.default_rope import (
    compute_default_rope_parameters,
    default_rope_in_registry,
)

_CONFIG = SimpleNamespace(rope_theta=10000.0, hidden_size=32, num_attention_heads=4)


class _ReadsTheRegistryWhenBuilt(torch.nn.Module):
    """The constructor of the ``diffusers_cosmos3`` rotary embeddings: ``ROPE_INIT_FUNCTIONS[rope_type]``."""

    def __init__(self) -> None:
        super().__init__()
        self.rope_init_fn = ROPE_INIT_FUNCTIONS["default"]
        inv_freq, self.attention_scaling = self.rope_init_fn(_CONFIG, None)  # [dim//2]
        self.register_buffer("inv_freq", inv_freq, persistent=False)


@pytest.mark.L0
@pytest.mark.CPU
def test_a_registry_without_default_holds_it_for_the_block_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # Transformers 5 has no "default" entry; Transformers 4 is brought to the same state for this node.
    monkeypatch.delitem(ROPE_INIT_FUNCTIONS, "default", raising=False)
    before = dict(ROPE_INIT_FUNCTIONS)
    with pytest.raises(KeyError):
        _ReadsTheRegistryWhenBuilt()

    with default_rope_in_registry():
        built = _ReadsTheRegistryWhenBuilt()

    assert built.rope_init_fn is compute_default_rope_parameters
    expected = 1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.int64).float() / 8))  # [4]
    torch.testing.assert_close(built.inv_freq, expected, rtol=0, atol=0)
    assert built.attention_scaling == 1.0
    assert ROPE_INIT_FUNCTIONS == before


@pytest.mark.L0
@pytest.mark.CPU
def test_a_failing_block_leaves_the_registry_as_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(ROPE_INIT_FUNCTIONS, "default", raising=False)
    before = dict(ROPE_INIT_FUNCTIONS)

    with pytest.raises(RuntimeError, match="construction failed"), default_rope_in_registry():
        assert ROPE_INIT_FUNCTIONS["default"] is compute_default_rope_parameters
        raise RuntimeError("construction failed")

    assert ROPE_INIT_FUNCTIONS == before


@pytest.mark.L0
@pytest.mark.CPU
def test_an_entry_already_in_the_registry_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    def transformers_4_default(config: object, device: object = None, **kwargs: object) -> tuple[torch.Tensor, float]:
        return torch.ones(1), 1.0

    monkeypatch.setitem(ROPE_INIT_FUNCTIONS, "default", transformers_4_default)

    with default_rope_in_registry():
        assert ROPE_INIT_FUNCTIONS["default"] is transformers_4_default

    assert ROPE_INIT_FUNCTIONS["default"] is transformers_4_default
