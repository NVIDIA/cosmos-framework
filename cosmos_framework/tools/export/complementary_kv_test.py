# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.
"""Exercise EMA selection and dense cross-head K/V folding through a real DCP."""

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch.nn import functional as F

from cosmos_framework.checkpoint.formats.checkpoint_readers import (
    DcpCheckpoint,
    MappedCheckpointSource,
    build_mapped_tensor_sources,
    key_mapping,
    stream_safetensors_checkpoint,
)
from cosmos_framework.tools.export.complementary_kv import fold_complementary_kv

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def checkpoint_source(tmp_path, *, omit=None, dtype=torch.bfloat16):
    rng = torch.Generator().manual_seed(7)
    tensors = {}
    for kind in ("k", "v"):
        prefix = f"net_ema.language_model.model.layers.0.self_attn.{kind}_proj_moe_gen."
        for suffix, shape in (("weight", (8, 6)), ("delta_a.weight", (8, 4)), ("delta_b.weight", (4, 6))):
            if suffix != omit:
                tensors[prefix + suffix] = torch.randn(shape, generator=rng)
    tensors.update({name.replace("net_ema.", "net."): value + 100 for name, value in list(tensors.items())})
    dcp.save(tensors, storage_writer=dcp.FileSystemWriter(tmp_path), no_dist=True)
    reader = DcpCheckpoint(dcp.FileSystemReader(tmp_path), use_ema_weights=True, output_dtype=dtype)
    source = MappedCheckpointSource(
        reader.tensor_names, reader.metadata, reader.load, key_mapping(reader.core_name), reader.load_many
    )
    return source, tensors


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_fold_matches_projection_forward_and_keeps_ema(tmp_path, dtype, scale):
    source, tensors = checkpoint_source(tmp_path, dtype=dtype)
    folded = fold_complementary_kv(source, rank=2, scale=scale, dtype=dtype)
    assert len(folded.tensor_names) == 2
    loaded = folded.load_many(list(folded.tensor_names))
    x = torch.randn(3, 6).to(dtype)
    for name in folded.tensor_names:
        prefix = name.removesuffix("weight")
        w, a, b = [tensors[prefix + suffix].to(dtype) for suffix in ("weight", "delta_a.weight", "delta_b.weight")]
        # This is the original ComplementaryKVLinear.forward order, including
        # casting before the dense A @ B product (not a per-head operation).
        expected = F.linear(x, w + scale * (a @ b))
        torch.testing.assert_close(F.linear(x, loaded[name]), expected, rtol=0, atol=0)
        torch.testing.assert_close(folded.load(name), loaded[name], rtol=0, atol=0)
        assert name.startswith("net_ema.")


def test_reject_partial_or_unconfigured_factors(tmp_path):
    source, _ = checkpoint_source(tmp_path, omit="delta_b.weight")
    with pytest.raises(ValueError, match="Incomplete"):
        fold_complementary_kv(source, rank=2, scale=1, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="does not enable"):
        fold_complementary_kv(source, rank=None, scale=1, dtype=torch.bfloat16)


def test_plain_checkpoint_is_unchanged():
    values = {"net_ema.proj.weight": torch.ones(3, 2)}
    source = MappedCheckpointSource(
        list(values), values.__getitem__, values.__getitem__, key_mapping(lambda name: name)
    )
    assert fold_complementary_kv(source, rank=None, scale=1, dtype=torch.bfloat16) is source
    with pytest.raises(ValueError, match="factors are missing"):
        fold_complementary_kv(source, rank=2, scale=1, dtype=torch.bfloat16)


def test_streamed_export_contains_merged_weights_not_factors(tmp_path):
    from safetensors.torch import load_file

    source, _ = checkpoint_source(tmp_path / "dcp")
    folded = fold_complementary_kv(source, rank=2, scale=1, dtype=torch.bfloat16)
    sources = build_mapped_tensor_sources([folded])
    output = tmp_path / "export"
    output.mkdir()
    stream_safetensors_checkpoint(
        sources,
        output_dir=output,
        filename_pattern="model{suffix}.safetensors",
        index_filename="model.safetensors.index.json",
        max_shard_size=100,
        max_load_size=100,
    )
    saved = {}
    for path in output.glob("*.safetensors"):
        saved.update(load_file(path))
    assert saved.keys() == sources.keys()
    assert all("delta_" not in key for key in saved)
    for name in folded.tensor_names:
        target, _ = folded.map_tensor(name, folded.metadata(name))
        torch.testing.assert_close(saved[target], folded.load(name), rtol=0, atol=0)
