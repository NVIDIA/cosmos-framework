# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint.metadata import ChunkStorageMetadata, MetadataIndex
from torch.distributed.checkpoint.planner import (
    LoadPlan,
    SavePlan,
    WriteItem,
    WriteItemType,
)

from cosmos_framework.checkpoint.formats.checkpoint_readers import (
    GEN_EXPERT_BIAS_SUFFIX,
    DcpCheckpoint,
    ExportDcpFileSystemReader,
    MappedCheckpointSource,
    SafetensorsCheckpoint,
    TensorFragment,
    _CachedHuggingFaceStorageReader,
    build_mapped_tensor_sources,
    key_mapping,
    stream_safetensors_checkpoint,
)
from cosmos_framework.checkpoint.storage.filesystem import FileSystemReader

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_safetensors_checkpoint_reuses_metadata_across_loads(tmp_path: Path) -> None:
    first = torch.arange(5, dtype=torch.float32)
    second = torch.arange(3, dtype=torch.int64)
    save_file({"first.weight": first}, tmp_path / "model-00001-of-00002.safetensors")
    save_file({"second.weight": second}, tmp_path / "model-00002-of-00002.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "first.weight": "model-00001-of-00002.safetensors",
                    "second.weight": "model-00002-of-00002.safetensors",
                }
            }
        )
    )
    checkpoint = SafetensorsCheckpoint(tmp_path)

    with patch.object(
        dcp.HuggingFaceStorageReader,
        "read_metadata",
        autospec=True,
        side_effect=dcp.HuggingFaceStorageReader.read_metadata,
    ) as read_metadata:
        torch.testing.assert_close(checkpoint.load_many(["first.weight"])["first.weight"], first)
        torch.testing.assert_close(checkpoint.load_many(["second.weight"])["second.weight"], second)

    assert read_metadata.call_count == 1


@pytest.mark.parametrize("change_path", [False, True])
def test_hugging_face_storage_reader_reset_clears_metadata(tmp_path: Path, change_path: bool) -> None:
    save_file({"before": torch.zeros(1)}, tmp_path / "model.safetensors")
    reader = _CachedHuggingFaceStorageReader(str(tmp_path))
    assert reader.read_metadata().state_dict_metadata.keys() == {"before"}

    replacement_path = tmp_path / "replacement" if change_path else tmp_path
    replacement_path.mkdir(exist_ok=True)
    save_file({"after": torch.ones(2)}, replacement_path / "model.safetensors")
    reader.reset(replacement_path if change_path else None)

    assert reader.read_metadata().state_dict_metadata.keys() == {"after"}


def test_export_dcp_reader_reuses_metadata_across_loads(tmp_path: Path) -> None:
    first = torch.arange(5, dtype=torch.float32) / 3
    second = torch.arange(3, dtype=torch.int64)
    dcp.save({"net_ema.first": first, "net_ema.second": second}, checkpoint_id=tmp_path, no_dist=True)
    reader = ExportDcpFileSystemReader(tmp_path)

    with patch.object(
        FileSystemReader, "read_metadata", autospec=True, side_effect=FileSystemReader.read_metadata
    ) as read_metadata:
        checkpoint = DcpCheckpoint(reader, use_ema_weights=True)
        torch.testing.assert_close(checkpoint.load("net_ema.first"), first.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(checkpoint.load("net_ema.second"), second, rtol=0, atol=0)

    assert read_metadata.call_count == 1


def test_export_dcp_reader_invalidates_global_metadata_on_reset(tmp_path: Path) -> None:
    original_path, replacement_path = tmp_path / "original", tmp_path / "replacement"
    dcp.save({"before": torch.zeros(1)}, checkpoint_id=original_path, no_dist=True)
    dcp.save({"after": torch.ones(2)}, checkpoint_id=replacement_path, no_dist=True)
    (original_path / "__3.metadata").write_bytes((replacement_path / ".metadata").read_bytes())
    reader = ExportDcpFileSystemReader(original_path)

    initial = reader.read_metadata()
    assert reader.read_metadata(rank=3).state_dict_metadata.keys() == {"after"}
    assert reader.read_metadata() is initial
    reader.reset()
    assert reader.read_metadata() is not initial
    reader.reset(replacement_path)
    assert reader.read_metadata().state_dict_metadata.keys() == {"after"}


def test_export_dcp_reader_reads_each_file_in_offset_order(tmp_path: Path) -> None:
    class ReversePlanReader(ExportDcpFileSystemReader):
        def prepare_local_plan(self, plan: LoadPlan) -> LoadPlan:
            items = sorted(plan.items, key=lambda item: self.storage_data[item.storage_index].offset, reverse=True)
            return super().prepare_local_plan(replace(plan, items=items))

    weights = {f"net_ema.layer_{index}": torch.arange(index + 3, dtype=torch.float32) / 3 for index in range(3)}
    dcp.save(weights, checkpoint_id=tmp_path, no_dist=True)
    reader = ReversePlanReader(tmp_path)
    checkpoint = DcpCheckpoint(reader, use_ema_weights=True)

    with patch.object(
        FileSystemReader, "read_data", autospec=True, side_effect=FileSystemReader.read_data
    ) as read_data:
        actual = checkpoint.load_many(list(weights))

    plan = read_data.call_args.args[1]
    locations = [reader.storage_data[item.storage_index] for item in plan.items]
    assert len({location.relative_path for location in locations}) == 1
    offsets = [location.offset for location in locations]
    assert len(set(offsets)) == len(weights)
    assert offsets == sorted(offsets)
    torch.testing.assert_close(actual, {key: value.bfloat16() for key, value in weights.items()}, rtol=0, atol=0)


def test_dcp_rows_stream_to_safetensors(tmp_path: Path) -> None:
    class RowChunksPlanner(dcp.DefaultSavePlanner):
        def create_local_plan(self) -> SavePlan:
            plan = super().create_local_plan()
            weight, *other_items = plan.items
            assert weight.tensor_data is not None
            chunks = []
            for row in (4, 2, 0):
                offset = torch.Size((row, 0))
                chunk = ChunkStorageMetadata(offset, torch.Size((2, 3)))
                chunks.append(
                    replace(
                        weight,
                        index=MetadataIndex(weight.index.fqn, offset),
                        type=WriteItemType.SHARD,
                        tensor_data=replace(weight.tensor_data, chunk=chunk),
                    )
                )
            return replace(plan, items=[*chunks, *other_items])

        def resolve_data(self, write_item: WriteItem) -> torch.Tensor:
            tensor = self.state_dict[write_item.index.fqn]
            if write_item.type == WriteItemType.SHARD:
                assert write_item.tensor_data is not None
                chunk = write_item.tensor_data.chunk
                tensor = tensor.narrow(0, chunk.offsets[0], chunk.sizes[0])
            return tensor

    weight = torch.arange(18, dtype=torch.float32).reshape(6, 3) / 3
    step = torch.tensor(7)
    bias_name = "layer.mlp_moe_gen.expert_bias"
    bias = torch.arange(5, dtype=torch.float32) / 3
    source = tmp_path / "dcp"
    dcp.save(
        {"net_ema.weight": weight, "net_ema.step": step, f"net_ema.{bias_name}": bias},
        checkpoint_id=source,
        planner=RowChunksPlanner(),
        no_dist=True,
    )
    checkpoint = DcpCheckpoint(
        ExportDcpFileSystemReader(source),
        use_ema_weights=True,
        preserve_dtype_for_suffixes=(GEN_EXPERT_BIAS_SUFFIX,),
    )
    records = checkpoint.fragment_records("net_ema.weight")
    assert records is not None
    assert [record.chunk.offsets[0] for record in records] == [0, 2, 4]
    assert checkpoint.fragment_records("net_ema.step") is None

    output = tmp_path / "safetensors"
    output.mkdir()
    checked_prefetch = False

    def prepare_fragment(_name: str, fragment: TensorFragment) -> torch.Tensor:
        nonlocal checked_prefetch
        if not checked_prefetch:
            assert submit.call_count == 2
            checked_prefetch = True
        return fragment.tensor

    with (
        patch.object(ThreadPoolExecutor, "submit", autospec=True, side_effect=ThreadPoolExecutor.submit) as submit,
        patch.object(checkpoint, "load", wraps=checkpoint.load) as load,
        patch.object(checkpoint, "load_fragments", wraps=checkpoint.load_fragments) as fragments,
    ):
        mapped = MappedCheckpointSource(
            checkpoint.tensor_names,
            checkpoint.metadata,
            checkpoint.load,
            key_mapping(checkpoint.core_name),
            load_fragments=checkpoint.load_fragments,
        )
        stream_safetensors_checkpoint(
            build_mapped_tensor_sources(
                [mapped],
                target_metadata={
                    "weight": torch.empty_like(weight, dtype=torch.bfloat16, device="meta"),
                    "step": torch.empty_like(step, device="meta"),
                    bias_name: torch.empty_like(bias, dtype=torch.bfloat16, device="meta"),
                },
                preserve_dtype_for_suffixes=(GEN_EXPERT_BIAS_SUFFIX,),
            ),
            output_dir=output,
            filename_pattern="model{suffix}.safetensors",
            index_filename="model.safetensors.index.json",
            max_shard_size=36,
            max_load_size=36,
            prepare_fragment=prepare_fragment,
        )
    fragments.assert_called_once()
    load.assert_called_once_with("net_ema.step")
    shards = sorted(output.glob("*.safetensors"))
    assert len(shards) == 2
    torch.testing.assert_close(
        {name: tensor for shard in shards for name, tensor in load_file(shard).items()},
        {"weight": weight.bfloat16(), "step": step, bias_name: bias},
        rtol=0,
        atol=0,
    )
