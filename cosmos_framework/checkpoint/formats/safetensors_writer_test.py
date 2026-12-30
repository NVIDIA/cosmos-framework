# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import errno
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load_file

from cosmos_framework.checkpoint.formats import safetensors_writer
from cosmos_framework.checkpoint.formats.safetensors_writer import (
    OutputShard,
    TensorFragment,
    TensorSource,
    write_fragment_window,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_fragment_shard_aligns_mixed_dtypes(tmp_path: Path) -> None:
    specs = {
        "weight": torch.empty(3, dtype=torch.bfloat16, device="meta"),
        "expert_bias": torch.empty((), dtype=torch.float32, device="meta"),
    }
    with safetensors_writer._create_fragment_shard(tmp_path / "weights.safetensors", specs) as (_, offsets):
        for name, tensor in specs.items():
            assert offsets[name] % tensor.element_size() == 0


def test_fragment_window_writes_one_source_to_two_shards(tmp_path: Path) -> None:
    weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)

    def load_fragments(names: Sequence[str]) -> Iterator[TensorFragment]:
        assert list(names) == ["source.weight"]
        yield TensorFragment("source.weight", weight[2:], row_start=2)
        yield TensorFragment("source.weight", weight[:2], row_start=0)

    source = TensorSource(
        "source.weight",
        weight.to("meta"),
        load=Mock(side_effect=AssertionError("Expected the fragment loader to read the weight.")),
        load_fragments=load_fragments,
    )
    shards = [
        OutputShard(0, "first.safetensors", ("first.weight",), weight.nbytes),
        OutputShard(1, "second.safetensors", ("second.weight",), weight.nbytes),
    ]

    def prepare_fragment(name: str, fragment: TensorFragment) -> torch.Tensor:
        return fragment.tensor + 10 if name == "second.weight" else fragment.tensor

    write_fragment_window(shards, {"first.weight": source, "second.weight": source}, tmp_path, prepare_fragment)

    assert {path.name for path in tmp_path.iterdir()} == {"first.safetensors", "second.safetensors"}
    torch.testing.assert_close(load_file(tmp_path / "first.safetensors"), {"first.weight": weight})
    torch.testing.assert_close(load_file(tmp_path / "second.safetensors"), {"second.weight": weight + 10})


@pytest.mark.parametrize(
    ("row_starts", "message"),
    [
        pytest.param((0,), "Incomplete Safetensors output", id="missing-tail"),
        pytest.param((0, 2), "Missing or overlapping fragments", id="gap"),
        pytest.param((0, 0), "Missing or overlapping fragments", id="overlap"),
    ],
)
def test_invalid_fragments_close_shards_without_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row_starts: tuple[int, ...], message: str
) -> None:
    weight = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    opened_fds: list[int] = []
    create_shard = safetensors_writer._create_fragment_shard

    @contextmanager
    def track_shard(path: Path, output_specs: Mapping[str, torch.Tensor]) -> Iterator[tuple[int, dict[str, int]]]:
        with create_shard(path, output_specs) as (fd, offsets):
            opened_fds.append(fd)
            yield fd, offsets

    monkeypatch.setattr(safetensors_writer, "_create_fragment_shard", track_shard)

    def load_fragments(names: Sequence[str]) -> Iterator[TensorFragment]:
        assert set(names) == {"complete", "invalid"}
        yield TensorFragment("complete", weight)
        for start in row_starts:
            yield TensorFragment("invalid", weight[start : start + 1], row_start=start)

    shards = [
        OutputShard(0, "complete.safetensors", ("complete",), weight.nbytes),
        OutputShard(1, "invalid.safetensors", ("invalid",), weight.nbytes),
    ]
    sources = {
        name: TensorSource(
            name,
            weight.to("meta"),
            load=Mock(side_effect=AssertionError("Expected the fragment loader to read the weight.")),
            load_fragments=load_fragments,
        )
        for name in ("complete", "invalid")
    }

    with pytest.raises(RuntimeError, match=message):
        write_fragment_window(shards, sources, tmp_path, lambda _, fragment: fragment.tensor)

    assert len(set(opened_fds)) == 2
    for fd in opened_fds:
        with pytest.raises(OSError) as exc_info:
            os.fstat(fd)
        assert exc_info.value.errno == errno.EBADF
    assert list(tmp_path.iterdir()) == []
