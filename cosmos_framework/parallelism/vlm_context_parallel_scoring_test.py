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

"""Sequence slices for an external CP objective: which positions a rank scores, and their reassembly."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cosmos_framework.parallelism.vlm_context_parallel import (
    SequenceShard,
    gather_rows,
    gather_window,
    shard_sequence,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_LENGTH = 7  # pads to 8 tokens on two ranks and 9 on three


@pytest.mark.parametrize(
    ("first", "count", "local", "offsets"),
    [
        (2, 7, [0, 1, 2, 3], [2, 3, 4, 5]),  # covers the whole slice
        (5, 1, [1], [0]),
        (8, 2, [], []),  # after the slice
        (0, 4, [], []),  # before the slice
    ],
)
def test_a_slice_owns_the_window_positions_it_holds(
    first: int, count: int, local: list[int], offsets: list[int]
) -> None:
    assert SequenceShard(start=4, width=4, length=10).owned(first, count) == (local, offsets)


@pytest.mark.parametrize(("first", "count"), [(8, 3), (-1, 2), (0, -1)])
def test_a_window_outside_the_sequence_is_refused(first: int, count: int) -> None:
    with pytest.raises(ValueError, match="lies outside the 10-token sequence"):
        SequenceShard(start=0, width=5, length=10).owned(first, count)


def _slice_and_reassemble(rank: int, world_size: int, rendezvous: str) -> None:
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=60)
    )
    try:
        group = dist.group.WORLD
        ids = torch.arange(1, _LENGTH + 1).unsqueeze(0)  # [1,L], replicated on every rank
        local, shard = shard_sequence(ids, group, position_axes=3)

        padded_length = _LENGTH + (-_LENGTH) % world_size
        width = padded_length // world_size
        assert shard == SequenceShard(start=rank * width, width=width, length=_LENGTH)
        globals_ = torch.arange(shard.start, shard.start + width)  # [W]
        assert torch.equal(local["input_ids"][0], torch.where(globals_ < _LENGTH, globals_ + 1, 0))
        assert torch.equal(local["attention_mask"][0], (globals_ < _LENGTH).long())
        # Padding repeats the last real position; real tokens keep their global positions on every axis.
        assert local["position_ids"].shape == (3, 1, width)
        assert torch.equal(local["position_ids"][:, 0], globals_.clamp(max=_LENGTH - 1).expand(3, -1))

        first, count = 2, 5
        positions, offsets = shard.owned(first, count)
        scores = torch.tensor([float(shard.start + position) for position in positions])  # [owned]
        assert torch.equal(gather_window(scores, offsets, count, group), torch.arange(first, first + count).double())
        rows = [("position", shard.start + position) for position in positions]
        assert gather_rows(rows, offsets, count, group) == [("position", p) for p in range(first, first + count)]
        assert gather_rows([None] * len(offsets), offsets, count, group) == [None] * count

        for row in (("rank", rank), None):
            with pytest.raises(RuntimeError, match="saw position 0 on two ranks"):
                gather_rows([row], [0], 1, group)
        with pytest.raises(RuntimeError, match="left a position without an owner"):
            gather_rows([], [], 1, group)
        with pytest.raises(ValueError, match="must be unpadded"):
            shard_sequence(ids, group, position_axes=3, attention_mask=torch.tensor([[1, 1, 1, 1, 1, 1, 0]]))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 3])
def test_ranks_slice_one_sequence_and_reassemble_its_window(world_size: int, tmp_path: Path) -> None:
    mp.spawn(_slice_and_reassemble, args=(world_size, (tmp_path / "rendezvous").as_uri()), nprocs=world_size, join=True)
