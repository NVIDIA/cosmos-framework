# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The materializer's output dtype (``materialize_hf --dtype``) through the REAL overlay and torch verification.

A tiny Qwen3.5-MoE base in the released layout (fused routed experts in the module layout, written with safetensors
directly: ``save_pretrained`` would revert them to per-expert tensors) and an fp32 consolidated checkpoint whose weights
are off the bf16 grid (an agent recipe's fp32 master weights). ``--dtype bfloat16`` must export exactly
``source.to(torch.bfloat16)``: BF16 shards, every tensor bitwise equal to the cast source, half the tensor bytes of the
default export, which keeps the source's fp32. An export of one dtype is refused by a request for the other, both ways,
before anything is built, and an overlay that casts differently (rounding toward zero) is refused by the verification.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers", minversion="5.8.1")

from cosmos_framework.posttrain.checkpoint.conversion import hf as hf_overlay
from cosmos_framework.posttrain.checkpoint.conversion.hf import ConversionError
from cosmos_framework.posttrain.checkpoint.tools import materialize_hf as mat

pytestmark = [pytest.mark.L1, pytest.mark.CPU]

SHARDS = 2


def _shard_tensors(directory: Path) -> dict[str, dict[str, Any]]:
    """``{name: header entry}`` over every shard the index lists (torch-free header read)."""
    weight_map = json.loads((directory / hf_overlay.INDEX_FILE).read_text())["weight_map"]
    found: dict[str, dict[str, Any]] = {}
    for shard in sorted(set(weight_map.values())):
        with open(directory / shard, "rb") as handle:
            size = struct.unpack("<Q", handle.read(8))[0]
            found.update({k: v for k, v in json.loads(handle.read(size)).items() if k != "__metadata__"})
    return found


def _tensor_bytes(entries: dict[str, dict[str, Any]]) -> int:
    return sum(entry["data_offsets"][1] - entry["data_offsets"][0] for entry in entries.values())


def _loaded(directory: Path) -> dict[str, torch.Tensor]:  # values: [*shape]
    from safetensors import safe_open

    weight_map = json.loads((directory / hf_overlay.INDEX_FILE).read_text())["weight_map"]
    tensors: dict[str, torch.Tensor] = {}
    for shard in sorted(set(weight_map.values())):
        with safe_open(str(directory / shard), framework="pt") as handle:
            tensors.update({key: handle.get_tensor(key) for key in handle.keys()})  # [*shape]
    return tensors


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, dict[str, torch.Tensor]]:
    """(base dir, checkpoint dir holding model.pt, the fp32 source state dict)."""
    from safetensors.torch import save_file
    from transformers import AutoModelForImageTextToText, PreTrainedModel, Qwen3_5MoeConfig

    from cosmos_framework.posttrain.tests.helpers.sft_packer import local_processor, local_tokenizer

    tokenizer = local_tokenizer()
    config = Qwen3_5MoeConfig(
        text_config=dict(
            vocab_size=len(tokenizer),
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            layer_types=["linear_attention", "full_attention"],
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [2, 3, 3],
            },
        ),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            # transformers 5.17 reads the vision rotary width from head_dim when it reloads the saved config.
            head_dim=8,
            in_channels=3,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=32,
            num_position_embeddings=16,
        ),
        image_token_id=len(tokenizer) - 4,
        video_token_id=len(tokenizer) - 3,
        vision_start_token_id=len(tokenizer) - 2,
        vision_end_token_id=len(tokenizer) - 1,
    )
    config.architectures = ["Qwen3_5MoeForConditionalGeneration"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        model = AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
        state = {name: tensor.detach().contiguous() for name, tensor in model.state_dict().items()}  # [*shape]
        # The trained fp32 master weights: off the bf16 grid, so a cast that rounds otherwise than to nearest differs.
        trained = {name: tensor.float() + 1e-3 * torch.randn(tensor.shape) for name, tensor in state.items()}
    assert state["model.language_model.layers.0.mlp.experts.gate_up_proj"].shape == (4, 16, 32), "fused, module layout"
    base = tmp_path / "base"
    base.mkdir()
    config.save_pretrained(base)
    names = sorted(state)
    weight_map = {}
    for index in range(SHARDS):
        shard = f"model-{index + 1:05d}-of-{SHARDS:05d}.safetensors"
        save_file({name: state[name] for name in names[index::SHARDS]}, str(base / shard), metadata={"format": "pt"})
        weight_map.update({name: shard for name in names[index::SHARDS]})
    (base / hf_overlay.INDEX_FILE).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    processor = local_processor(tokenizer)
    processor.save_pretrained(base)
    processor.image_processor.save_pretrained(base)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    torch.save({"net": trained}, checkpoint / "model.pt")

    original_save = PreTrainedModel.save_pretrained

    def save_at_fixture_scale(self: PreTrainedModel, directory: str, **kwargs: Any) -> None:
        # The production bound is 5GB; the export is sharded at fixture scale so its casts and verification cross
        # several shards (as test_checkpoint_hf_overlay.py does).
        original_save(self, directory, **{**kwargs, "max_shard_size": "20KB"})

    monkeypatch.setattr(PreTrainedModel, "save_pretrained", save_at_fixture_scale)
    return base, checkpoint, trained


def _request(base: Path, checkpoint: Path, out: Path, count: int, dtype: str | None = None) -> str:
    return mat.run_request(
        base=str(base), out=str(out), ckpt_dir=str(checkpoint), min_tensors=1, expect_tensors=count, dtype=dtype
    )


def test_bfloat16_export_is_the_cast_source_bitwise_at_half_the_bytes(
    tmp_path: Path, source: tuple[Path, Path, dict[str, torch.Tensor]]
) -> None:
    base, checkpoint, trained = source
    out_bf16, out_default = tmp_path / "export-bf16", tmp_path / "export"
    assert _request(base, checkpoint, out_bf16, len(trained), "bfloat16") == "built"
    assert _request(base, checkpoint, out_default, len(trained)) == "built"

    bf16_headers, default_headers = _shard_tensors(out_bf16), _shard_tensors(out_default)
    assert set(bf16_headers) == set(default_headers) == set(trained)
    assert {entry["dtype"] for entry in bf16_headers.values()} == {"BF16"}
    assert {entry["dtype"] for entry in default_headers.values()} == {"F32"}, "without --dtype the source's fp32 stays"
    assert _tensor_bytes(bf16_headers) * 2 == _tensor_bytes(default_headers)
    exported, kept = _loaded(out_bf16), _loaded(out_default)
    moved = 0
    for name, tensor in trained.items():  # [*shape]
        expected = tensor.to(torch.bfloat16)  # [*shape] the contract: source.to(bfloat16), round to nearest even
        assert exported[name].dtype == torch.bfloat16 and torch.equal(exported[name], expected), name
        assert kept[name].dtype == torch.float32 and torch.equal(kept[name], tensor), name
        moved += not torch.equal(expected.float(), tensor)
    assert moved == len(trained), "every source tensor is off the bf16 grid, so the cast is exercised everywhere"

    marker = json.loads((out_bf16 / mat.MATERIALIZED_MARKER).read_text())
    assert marker["identity"]["dtype"] == "bfloat16" and marker["options"]["dtype"] == "bfloat16"
    assert marker["verify"]["torch"] is True and marker["verify"]["dtype"] == "bfloat16"
    assert marker["verify"]["bitwise_equal_tensors"] == len(trained)
    assert marker["verify"]["tensor_sha256"]["lm_head.weight"] == hf_overlay.tensor_sha256(
        trained["lm_head.weight"].to(torch.bfloat16)
    ), "the digests are of the exported (cast) tensors"
    default = json.loads((out_default / mat.MATERIALIZED_MARKER).read_text())
    assert "dtype" not in default["identity"] and "dtype" not in default["options"] and "dtype" not in default["verify"]
    # On disk about half: the tensor bytes are exactly half (above); headers and shard count differ a little at this scale.
    assert 0.4 < marker["verify"]["bytes"] / default["verify"]["bytes"] < 0.6

    # One dtype's export is refused by a request for the other, both ways, and nothing is touched.
    before = {path.name: path.stat().st_mtime_ns for path in out_bf16.iterdir()}
    with pytest.raises(
        mat.MaterializeRefusedError, match="built in --dtype bfloat16, this request asks for the source"
    ):
        _request(base, checkpoint, out_bf16, len(trained))
    with pytest.raises(mat.MaterializeRefusedError, match="built in the source's dtypes .*asks for --dtype bfloat16"):
        _request(base, checkpoint, out_default, len(trained), "bfloat16")
    assert {path.name: path.stat().st_mtime_ns for path in out_bf16.iterdir()} == before
    assert _request(base, checkpoint, out_bf16, len(trained), "bfloat16") == "skipped"


def test_an_overlay_that_casts_otherwise_is_refused_by_the_verification(
    tmp_path: Path, source: tuple[Path, Path, dict[str, torch.Tensor]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reverse control of the contract: the overlay's cast replaced by one that rounds toward zero (the low 16 bits of
    each fp32 value dropped). The verification computes ``source.to(bfloat16)`` itself, so the build is refused and
    nothing is published."""
    base, checkpoint, trained = source

    def truncating_cast(state_dict: dict[str, torch.Tensor], dtype: str | None) -> dict[str, torch.Tensor]:
        bits = {name: tensor.float().contiguous().view(torch.int32) & -65536 for name, tensor in state_dict.items()}
        return {name: value.view(torch.float32).to(torch.bfloat16) for name, value in bits.items()}  # [*shape]

    monkeypatch.setattr(hf_overlay, "cast_state_dict", truncating_cast)
    out = tmp_path / "export-truncated"
    with pytest.raises(ConversionError, match=r"failed at the verification \(torch\) stage.*cast to bfloat16"):
        _request(base, checkpoint, out, len(trained), "bfloat16")
    assert not out.exists() and not Path(f"{out}.tmp").exists()
    # The same overlay without a dtype never casts: the default export is built and verified as before.
    assert _request(base, checkpoint, tmp_path / "export", len(trained)) == "built"
    assert os.path.isfile(tmp_path / "export" / mat.MATERIALIZED_MARKER)
