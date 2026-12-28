# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.

import errno
import json
import os
import shutil
import struct
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file

from cosmos_framework.tools.export.safetensors_copy import copy_safetensors_shard

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_copy_whole_shard_rewrites_header_and_preserves_payload(tmp_path: Path) -> None:
    source = tmp_path / "source.safetensors"
    destination = tmp_path / "destination.safetensors"
    weight = torch.tensor([[1.25, -2.0], [3.5, 0.125]], dtype=torch.float32)
    indices = torch.tensor([3, -5, 7], dtype=torch.int64)
    weights = {"model.language_model.layers.0.projection.weight": weight, "model.language_model.indices": indices}
    save_file(weights, source)
    source_bytes = source.read_bytes()
    payload_start = 8 + int.from_bytes(source_bytes[:8], "little")

    names = {"model.language_model.layers.0.projection.weight": "weight", "model.language_model.indices": "indices"}
    with patch.object(shutil, "copyfile", wraps=shutil.copyfile) as copyfile:
        copy_safetensors_shard(source, destination, names)
    copyfile.assert_called_once()

    destination_bytes = destination.read_bytes()
    assert destination_bytes[:8] == source_bytes[:8]
    assert destination_bytes[8:payload_start] != source_bytes[8:payload_start]
    assert destination_bytes[payload_start:] == source_bytes[payload_start:]
    assert source.read_bytes() == source_bytes
    torch.testing.assert_close(load_file(destination), {"weight": weight, "indices": indices}, rtol=0, atol=0)


def test_copy_whole_shard_writes_larger_header_when_names_do_not_fit(tmp_path: Path) -> None:
    source = tmp_path / "source.safetensors"
    destination = tmp_path / "destination.safetensors"
    weights = {
        "a": torch.tensor([[2.0, -3.0]], dtype=torch.float32),
        "b": torch.tensor([13, -17, 19], dtype=torch.int64),
    }
    save_file(weights, source)
    source_bytes = source.read_bytes()
    source_header_size = int.from_bytes(source_bytes[:8], "little")
    names = {name: f"model.language_model.layers.0.projection_{name}.weight" for name in weights}

    with patch.object(shutil, "copyfile", wraps=shutil.copyfile) as copyfile:
        copy_safetensors_shard(source, destination, names)
    copyfile.assert_not_called()

    destination_bytes = destination.read_bytes()
    destination_header_size = int.from_bytes(destination_bytes[:8], "little")
    assert destination_header_size > source_header_size
    assert destination_bytes[8 + destination_header_size :] == source_bytes[8 + source_header_size :]
    expected = {target: weights[name] for name, target in names.items()}
    torch.testing.assert_close(load_file(destination), expected, rtol=0, atol=0)


def test_copy_subset_keeps_float_aligned_after_dropping_one_byte(tmp_path: Path) -> None:
    source = tmp_path / "source.safetensors"
    destination = tmp_path / "destination.safetensors"
    # save_file would put the float first, so build an aligned source in the opposite order.
    header = {
        "keep": {"dtype": "U8", "shape": [3], "data_offsets": [0, 3]},
        "drop": {"dtype": "U8", "shape": [1], "data_offsets": [3, 4]},
        "bias": {"dtype": "F32", "shape": [], "data_offsets": [4, 8]},
    }
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    source.write_bytes(struct.pack("<Q", len(encoded)) + encoded + struct.pack("<4Bf", 1, 2, 3, 4, 5.0))

    copy_safetensors_shard(source, destination, {"keep": "indices", "bias": "bias"})

    data = destination.read_bytes()
    payload_start = 8 + int.from_bytes(data[:8], "little")
    output_header = json.loads(data[8:payload_start])
    assert (payload_start + output_header["bias"]["data_offsets"][0]) % 4 == 0
    original = load_file(source)
    torch.testing.assert_close(load_file(destination), {"indices": original["keep"], "bias": original["bias"]})


def test_copy_shard_resumes_after_partial_sendfile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source.safetensors"
    destination = tmp_path / "destination.safetensors"
    weights = {
        "a": torch.arange(1, 7, dtype=torch.int32).reshape(2, 3),
        "b": torch.tensor([73, 79], dtype=torch.int32),
        "c": torch.tensor([-4, 17, -23], dtype=torch.int32),
    }
    save_file(weights, source)
    source_bytes = source.read_bytes()
    payload_start = 8 + int.from_bytes(source_bytes[:8], "little")
    header = json.loads(source_bytes[8:payload_start])
    first, _, last = sorted(weights, key=lambda name: header[name]["data_offsets"])
    start, end = header[first]["data_offsets"]
    prefix_size = 5
    calls: list[tuple[int, int]] = []

    def partial_sendfile(out_fd: int, in_fd: int, offset: int, count: int) -> int:
        calls.append((offset, count))
        if len(calls) == 1:
            return os.write(out_fd, os.pread(in_fd, prefix_size, offset))
        raise OSError(errno.EINVAL, "sendfile unsupported")

    monkeypatch.setattr(os, "sendfile", partial_sendfile, raising=False)
    copy_safetensors_shard(source, destination, {first: "first", last: "last"})

    assert calls == [
        (payload_start + start, end - start),
        (payload_start + start + prefix_size, end - start - prefix_size),
    ]
    torch.testing.assert_close(load_file(destination), {"first": weights[first], "last": weights[last]}, rtol=0, atol=0)
