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

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cosmos_framework.data.augmentors.augmentor import Augmentor
from cosmos_framework.data.augmentors.deterministic_rng import (
    DeterministicAugmentor,
    sample_identity_seed,
    sample_seed,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Augmentor(Augmentor):
    def __init__(self) -> None:
        pass

    def __call__(self, data: dict[str, object]) -> tuple[float, float, float]:
        return (
            random.random(),
            float(np.random.random()),
            torch.rand(()).item(),  # []
        )


def _assert_numpy_state_equal(
    first: tuple,
    second: tuple,
) -> None:
    assert first[0] == second[0]
    assert np.array_equal(first[1], second[1])
    assert first[2:] == second[2:]


def test_sample_rng_is_stable_and_restored() -> None:
    sample = {"__url__": "shard", "__key__": "sample"}
    random.seed(7)
    np.random.seed(8)
    initial_torch_state = torch.Generator(device="cpu").manual_seed(9).get_state()  # [N_state]
    torch.set_rng_state(initial_torch_state)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()  # [N_state]

    augmentor = DeterministicAugmentor(_Augmentor())
    assert augmentor(sample) == augmentor(sample)
    assert random.getstate() == python_state
    _assert_numpy_state_equal(np.random.get_state(), numpy_state)
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_sample_rng_varies_by_epoch_and_preserves_epoch_zero() -> None:
    epoch_zero = {
        "__url__": SimpleNamespace(
            root="shard",
            sample_meta=SimpleNamespace(sample_epoch=0),
        ),
        "__key__": "sample",
    }
    epoch_one = {
        "__url__": SimpleNamespace(
            root="shard",
            sample_meta=SimpleNamespace(sample_epoch=1),
        ),
        "__key__": "sample",
    }
    legacy = {"__url__": "shard", "__key__": "sample"}

    augmentor = DeterministicAugmentor(_Augmentor())
    assert sample_seed(epoch_zero) == sample_seed(legacy)
    assert sample_seed(epoch_one) != sample_seed(epoch_zero)
    assert augmentor(epoch_one) == augmentor(epoch_one)
    assert augmentor(epoch_one) != augmentor(epoch_zero)


def test_top_level_sample_epoch_takes_precedence() -> None:
    sample = {
        "__url__": SimpleNamespace(
            root="shard",
            sample_meta=SimpleNamespace(sample_epoch=1),
        ),
        "__key__": "sample",
        "sample_epoch": 2,
    }
    epoch_two = {
        "__url__": SimpleNamespace(
            root="shard",
            sample_meta=SimpleNamespace(sample_epoch=2),
        ),
        "__key__": "sample",
    }

    assert sample_seed(sample) == sample_seed(epoch_two)
    assert sample_seed(sample) == sample_identity_seed("shard", "sample", epoch=2)


def test_local_mirror_prefix_does_not_change_sample_seed() -> None:
    remote = {"__url__": SimpleNamespace(root="dataset/shards"), "__key__": "sample"}
    local = {
        "__url__": SimpleNamespace(
            root="/mirror/dataset/shards",
            meta=SimpleNamespace(opts={"local_data_prefix": "/mirror"}),
        ),
        "__key__": "sample",
    }

    assert sample_seed(local) == sample_seed(remote)
