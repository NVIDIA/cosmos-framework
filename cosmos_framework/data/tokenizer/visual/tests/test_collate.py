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

"""Tests for cosmos3 tokenizer datasets module.

Key config parameters being tested:
- patch_size: [1, 16, 16]
- min_resolution: [64, 64]
- max_resolution: [512, 512]
- size_factor: 16
- temporal_padding_to: 1
- text_context_length: 64
- collate_key: ["text_inputs", "text_targets"]
- concat_key: ["feats", "coords"]
"""

from pathlib import Path
from typing import Any

import pytest
import torch

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


# ============================================================================
# Test: Collate Functions
# ============================================================================


def test_sparse_stack_collate_fn_basic():
    """Test sparse_stack_collate_fn with basic batch."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn

    collate_fn = get_sparse_stack_collate_fn(
        collate_keys=["text_inputs", "text_targets"],
        concat_keys=["feats", "coords"],
    )

    # Create mock batch (2 samples)
    batch = [
        {
            "feats": torch.rand(16, 768),  # 16 patches, 768 features
            "coords": torch.randint(0, 4, (16, 4)),  # (T, H, W, Z)
            "text_inputs": torch.randint(0, 1000, (64,)),
            "text_targets": torch.randint(0, 1000, (64,)),
        },
        {
            "feats": torch.rand(25, 768),  # 25 patches
            "coords": torch.randint(0, 4, (25, 4)),
            "text_inputs": torch.randint(0, 1000, (64,)),
            "text_targets": torch.randint(0, 1000, (64,)),
        },
    ]

    result = collate_fn(batch)

    # Check text tensors are stacked
    assert result["text_inputs"].shape == (2, 64), f"Expected (2, 64), got {result['text_inputs'].shape}"
    assert result["text_targets"].shape == (2, 64), f"Expected (2, 64), got {result['text_targets'].shape}"

    # Check feats are concatenated
    total_patches = 16 + 25
    assert result["feats"].shape == (total_patches, 768), (
        f"Expected ({total_patches}, 768), got {result['feats'].shape}"
    )

    # Check coords have batch index prepended (N, 4) -> (N, 5)
    assert result["coords"].shape == (total_patches, 5), f"Expected ({total_patches}, 5), got {result['coords'].shape}"

    # Verify batch indices
    # First 16 coords should have batch_idx=0, next 25 should have batch_idx=1
    assert (result["coords"][:16, 0] == 0).all(), "First sample should have batch_idx=0"
    assert (result["coords"][16:, 0] == 1).all(), "Second sample should have batch_idx=1"

    print("test_sparse_stack_collate_fn_basic PASSED!")


def test_sparse_stack_collate_fn_max_seq_len():
    """Test sparse_stack_collate_fn respects max_seq_len."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn

    collate_fn = get_sparse_stack_collate_fn(
        collate_keys=[],
        concat_keys=["feats", "coords"],
        max_seq_len=30,  # Limit to 30 tokens
    )

    # Create batch where total exceeds max_seq_len
    batch = [
        {
            "feats": torch.rand(20, 768),
            "coords": torch.randint(0, 4, (20, 4)),
        },
        {
            "feats": torch.rand(20, 768),
            "coords": torch.randint(0, 4, (20, 4)),
        },
    ]

    result = collate_fn(batch)

    # Should only include first sample (20 tokens) since adding second (40 total) exceeds max_seq_len
    assert result["feats"].shape[0] == 20, f"Expected 20 tokens (max_seq_len limit), got {result['feats'].shape[0]}"
    assert result["collate_raw_samples"].item() == 2
    assert result["collate_used_samples"].item() == 1
    assert result["collate_dropped_samples"].item() == 1
    assert result["collate_sample_utilization"].item() == 0.5

    print("test_sparse_stack_collate_fn_max_seq_len PASSED!")


def test_sparse_stack_collate_fn_skips_oversize_first_sample() -> None:
    """Oversize leading samples should be dropped instead of forcing an empty batch."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn

    collate_fn = get_sparse_stack_collate_fn(
        collate_keys=["text_inputs", "text_targets"],
        concat_keys=["feats", "coords"],
        max_seq_len=30,
    )

    batch = [
        {
            "feats": torch.rand(40, 768),
            "coords": torch.randint(0, 4, (40, 4)),
            "text_inputs": torch.randint(0, 1000, (8,)),
            "text_targets": torch.randint(0, 1000, (8,)),
        },
        {
            "feats": torch.rand(20, 768),
            "coords": torch.randint(0, 4, (20, 4)),
            "text_inputs": torch.randint(0, 1000, (8,)),
            "text_targets": torch.randint(0, 1000, (8,)),
        },
    ]

    result = collate_fn(batch)

    assert result["feats"].shape == (20, 768)
    assert result["coords"].shape == (20, 5)
    assert result["text_inputs"].shape == (1, 8)
    assert result["text_targets"].shape == (1, 8)
    assert result["collate_raw_samples"].item() == 2
    assert result["collate_used_samples"].item() == 1
    assert result["collate_dropped_samples"].item() == 1


def test_sparse_stack_collate_fn_returns_structured_empty_batch_for_all_oversize_samples() -> None:
    """All-oversize batches should still preserve the expected output schema."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_stack_collate_fn

    collate_fn = get_sparse_stack_collate_fn(
        collate_keys=["text_inputs", "text_targets"],
        concat_keys=["feats", "coords"],
        max_seq_len=10,
    )

    batch = [
        {
            "feats": torch.rand(20, 768),
            "coords": torch.randint(0, 4, (20, 4)),
            "text_inputs": torch.randint(0, 1000, (8,)),
            "text_targets": torch.randint(0, 1000, (8,)),
        }
    ]

    result = collate_fn(batch)

    assert result["feats"].shape == (0, 768)
    assert result["coords"].shape == (0, 5)
    assert result["text_inputs"].shape == (0, 8)
    assert result["text_targets"].shape == (0, 8)
    assert result["collate_raw_samples"].item() == 1
    assert result["collate_used_samples"].item() == 0
    assert result["collate_dropped_samples"].item() == 1


def test_sparse_pack_collate_fn():
    """Test sparse_pack_collate_fn avoids unused tail padding for one pack."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=128,
        packed_batch_size=1,
        pad_token_id=0,
        output_position_ids=True,
        output_segment_ids=True,
        pad_to_max_seq_len=False,
    )

    # Create batch with variable-length sequences
    batch = [
        {
            "feats": torch.rand(4, 768),
            "coords": torch.randint(0, 4, (4, 4)),
            "text_inputs": torch.randint(1, 1000, (30,)),
            "text_targets": torch.randint(1, 1000, (30,)),
            "image_patch_indices": torch.arange(4),
        },
        {
            "feats": torch.rand(6, 768),
            "coords": torch.randint(0, 4, (6, 4)),
            "text_inputs": torch.randint(1, 1000, (40,)),
            "text_targets": torch.randint(1, 1000, (40,)),
            "image_patch_indices": torch.arange(6),
        },
    ]

    result = collate_fn(batch)

    expected_seq_len = 30 + 40
    assert result["text_inputs"].shape == (1, expected_seq_len), (
        f"Expected (1, {expected_seq_len}), got {result['text_inputs'].shape}"
    )
    assert result["text_targets"].shape == (1, expected_seq_len), (
        f"Expected (1, {expected_seq_len}), got {result['text_targets'].shape}"
    )

    # Check optional outputs
    assert "segment_ids" in result, "Missing segment_ids"
    assert "position_ids" in result, "Missing position_ids"
    assert result["segment_ids"].shape == (1, expected_seq_len)
    assert result["position_ids"].shape == (1, expected_seq_len)
    assert torch.all(result["segment_ids"][0] >= 0), "Single packed group should not include tail padding"

    # Check coords have segment index prepended
    assert result["coords"].shape[1] == 5, "Coords should have 5 columns after collation"
    assert result["collate_raw_samples"].item() == 2
    assert result["collate_used_samples"].item() == 2
    assert result["collate_dropped_samples"].item() == 0
    assert result["collate_output_groups"].item() == 1

    print("test_sparse_pack_collate_fn PASSED!")


def _make_visual_pack_sample(
    *,
    text_inputs: torch.Tensor,
    image_patch_indices: torch.Tensor,
    image_token_counts_by_visual: list[int] | None = None,
    visual_media_types: list[str] | None = None,
) -> dict[str, Any]:  # text_inputs: [S], image_patch_indices: [N_padded]
    """Build one minimal visual sample for packed-collate contract tests."""
    num_features = max(len(image_patch_indices), 1)
    sample: dict[str, Any] = {
        "feats": torch.zeros(num_features, 4),  # [N,C]
        "coords": torch.zeros(num_features, 4, dtype=torch.long),  # [N,4]
        "text_inputs": text_inputs,  # [S]
        "text_targets": text_inputs.clone(),  # [S]
        "image_patch_indices": image_patch_indices,  # [N_padded]
    }
    if image_token_counts_by_visual is not None:
        sample["image_token_counts_by_visual"] = image_token_counts_by_visual
    if visual_media_types is not None:
        sample["visual_media_types"] = visual_media_types
    return sample


def test_sparse_pack_collate_validates_visual_coverage_and_compacts_padding() -> None:
    """Host collation should enforce exact visual coverage and remove -1 padding."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    vision_token_id = 22
    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=4,
        packed_batch_size=1,
        vision_token_id=vision_token_id,
        pad_to_max_seq_len=False,
    )
    sample = _make_visual_pack_sample(
        text_inputs=torch.tensor([vision_token_id, 7, vision_token_id], dtype=torch.long),  # [S]
        image_patch_indices=torch.tensor([0, -1, 2], dtype=torch.long),  # [N_padded]
    )

    result = collate_fn([sample])

    expected_indices = torch.tensor([0, 2], dtype=torch.long)  # [N]
    assert torch.equal(result["image_patch_indices"], expected_indices)


@pytest.mark.parametrize("invalid_token_id", [-1, 8])
def test_sparse_pack_collate_rejects_text_ids_outside_decoder_vocabulary(invalid_token_id: int) -> None:
    """Packed host collation must reject invalid embedding indices with sample context."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=4,
        packed_batch_size=1,
        text_vocab_size=8,
        pad_to_max_seq_len=False,
    )
    sample = _make_visual_pack_sample(
        text_inputs=torch.tensor([1, invalid_token_id], dtype=torch.long),  # [S]
        image_patch_indices=torch.empty(0, dtype=torch.long),  # [0]
    )
    sample["__key__"] = "caption-row"
    sample["__url__"] = "s3://caption-shard"

    with pytest.raises(ValueError, match=rf"input token ID {invalid_token_id}.*sample_keys=\['caption-row'\]"):
        collate_fn([sample])


def test_sparse_pack_collate_rejects_target_ids_outside_decoder_vocabulary() -> None:
    """Packed host collation must reject invalid loss targets while allowing -100."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=4,
        packed_batch_size=1,
        text_vocab_size=8,
        pad_to_max_seq_len=False,
    )
    sample = _make_visual_pack_sample(
        text_inputs=torch.tensor([1, 2], dtype=torch.long),  # [S]
        image_patch_indices=torch.empty(0, dtype=torch.long),  # [0]
    )
    sample["text_targets"] = torch.tensor([-100, 8], dtype=torch.long)  # [S]
    sample["__key__"] = "caption-target-row"

    with pytest.raises(ValueError, match=r"target token ID 8.*sample_keys=\['caption-target-row'\]"):
        collate_fn([sample])


def test_sparse_pack_collate_accepts_distinct_image_and_video_placeholders() -> None:
    """Packed validation must count both Edge media placeholder IDs exactly once."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=4,
        packed_batch_size=1,
        vision_token_id=(18, 19),
        vision_token_id_by_media_type={"image": 19, "video": 18},
        pad_to_max_seq_len=False,
    )
    sample = _make_visual_pack_sample(
        text_inputs=torch.tensor([19, 7, 18], dtype=torch.long),  # [S]
        image_patch_indices=torch.tensor([0, 2], dtype=torch.long),  # [N]
        image_token_counts_by_visual=[1, 1],
        visual_media_types=["image", "video"],
    )

    result = collate_fn([sample])

    assert torch.equal(result["image_patch_indices"], torch.tensor([0, 2], dtype=torch.long))


def test_sparse_pack_collate_rejects_swapped_distinct_media_placeholders() -> None:
    """Per-visual validation must reject IDs that disagree with declared media order."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=4,
        packed_batch_size=1,
        vision_token_id=(18, 19),
        vision_token_id_by_media_type={"image": 19, "video": 18},
        pad_to_max_seq_len=False,
    )
    sample = _make_visual_pack_sample(
        text_inputs=torch.tensor([19, 7, 18], dtype=torch.long),  # [S]
        image_patch_indices=torch.tensor([0, 2], dtype=torch.long),  # [N]
        image_token_counts_by_visual=[1, 1],
        visual_media_types=["video", "image"],
    )

    with pytest.raises(ValueError, match="declares media type 'video'.*token ID 18"):
        collate_fn([sample])


def test_sparse_pack_collate_rejects_jointly_reordered_indices_and_media_types() -> None:
    """Reordering indices and media metadata together must not bypass identity validation."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=4,
        packed_batch_size=1,
        vision_token_id=(18, 19),
        vision_token_id_by_media_type={"image": 19, "video": 18},
        pad_to_max_seq_len=False,
    )
    sample = _make_visual_pack_sample(
        text_inputs=torch.tensor([19, 7, 18], dtype=torch.long),  # [S]
        image_patch_indices=torch.tensor([2, 0], dtype=torch.long),  # [N]
        image_token_counts_by_visual=[1, 1],
        visual_media_types=["video", "image"],
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        collate_fn([sample])


def test_sparse_pack_collate_rejects_reordered_same_media_indices() -> None:
    """Monotonicity must preserve feature order when media IDs cannot distinguish visuals."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=4,
        packed_batch_size=1,
        vision_token_id=(18, 19),
        vision_token_id_by_media_type={"image": 19, "video": 18},
        pad_to_max_seq_len=False,
    )
    sample = _make_visual_pack_sample(
        text_inputs=torch.tensor([19, 7, 19], dtype=torch.long),  # [S]
        image_patch_indices=torch.tensor([2, 0], dtype=torch.long),  # [N]
        image_token_counts_by_visual=[1, 1],
        visual_media_types=["image", "image"],
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        collate_fn([sample])


def test_sparse_pack_collate_rejects_unindexed_visual_placeholder() -> None:
    """Every packed vision placeholder must have exactly one feature index."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    vision_token_id = 22
    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=4,
        packed_batch_size=1,
        vision_token_id=vision_token_id,
        pad_to_max_seq_len=False,
    )
    sample = _make_visual_pack_sample(
        text_inputs=torch.tensor([vision_token_id, vision_token_id], dtype=torch.long),  # [S]
        image_patch_indices=torch.tensor([0], dtype=torch.long),  # [N]
    )

    with pytest.raises(ValueError, match="coverage must be one-to-one"):
        collate_fn([sample])


@pytest.mark.parametrize(
    ("text_inputs", "image_patch_indices", "error_type", "error_match"),
    [
        ([22], [-2], ValueError, "padding sentinel"),
        ([22], [1], ValueError, "range"),
        ([22, 22], [0, 0], ValueError, "duplicate"),
        ([7, 22], [0], ValueError, "vision placeholder"),
        ([22], [0.0], TypeError, "signed integer dtype"),
    ],
)
def test_sparse_pack_collate_rejects_invalid_visual_indices(
    text_inputs: list[int],
    image_patch_indices: list[int] | list[float],
    error_type: type[Exception],
    error_match: str,
) -> None:
    """Visual index value checks should run in host collation, not model forward."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=4,
        packed_batch_size=1,
        vision_token_id=22,
        pad_to_max_seq_len=False,
    )
    sample = _make_visual_pack_sample(
        text_inputs=torch.tensor(text_inputs, dtype=torch.long),  # [S]
        image_patch_indices=torch.tensor(image_patch_indices),  # [N]
    )

    with pytest.raises(error_type, match=error_match):
        collate_fn([sample])


def test_sparse_pack_collate_fn_tracks_multi_pack_utilization() -> None:
    """Test multi-pack collation only pads to the longest realized packed group."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=64,
        packed_batch_size=2,
        pad_token_id=0,
        output_segment_ids=True,
        pad_to_max_seq_len=False,
    )
    batch = [
        {
            "feats": torch.rand(4, 768),
            "coords": torch.randint(0, 4, (4, 4)),
            "text_inputs": torch.randint(1, 1000, (40,)),
            "text_targets": torch.randint(1, 1000, (40,)),
            "image_patch_indices": torch.arange(4),
        },
        {
            "feats": torch.rand(4, 768),
            "coords": torch.randint(0, 4, (4, 4)),
            "text_inputs": torch.randint(1, 1000, (20,)),
            "text_targets": torch.randint(1, 1000, (20,)),
            "image_patch_indices": torch.arange(4),
        },
        {
            "feats": torch.rand(4, 768),
            "coords": torch.randint(0, 4, (4, 4)),
            "text_inputs": torch.randint(1, 1000, (40,)),
            "text_targets": torch.randint(1, 1000, (40,)),
            "image_patch_indices": torch.arange(4),
        },
    ]

    result = collate_fn(batch)

    assert result["text_inputs"].shape == (2, 60)
    assert result["segment_ids"].shape == (2, 60)
    assert torch.all(result["segment_ids"][0, :60] >= 0)
    assert torch.all(result["segment_ids"][1, 40:] == -1)
    valid_image_patch_indices = result["image_patch_indices"][result["image_patch_indices"] >= 0]
    assert torch.any(valid_image_patch_indices == 60), "Second packed row should offset by realized row stride"
    assert result["collate_raw_samples"].item() == 3
    assert result["collate_used_samples"].item() == 3
    assert result["collate_dropped_samples"].item() == 0
    assert result["collate_output_groups"].item() == 2


def test_sparse_pack_collate_fn_preserves_segment_metadata() -> None:
    """Packed collate should keep source metadata aligned with packed segments."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=64,
        packed_batch_size=2,
        pad_token_id=0,
        output_segment_ids=True,
        pad_to_max_seq_len=False,
    )
    batch = [
        {
            "__key__": "sample_a",
            "__url__": "gs://bucket/source-a.tar",
            "dataset_name": "source_a",
            "feats": torch.rand(2, 4),  # [N,C]
            "coords": torch.randint(0, 4, (2, 4)),  # [N,4]
            "text_inputs": torch.randint(1, 1000, (40,)),  # [S]
            "text_targets": torch.randint(1, 1000, (40,)),  # [S]
            "image_patch_indices": torch.arange(2),  # [N]
            "image_token_counts_by_visual": [1, 1],
            "image_token_block_counts_by_visual": [[1], [1]],
            "image_token_block_prefixes_by_visual": [[""], [""]],
            "visual_media_types": ["image", "image"],
        },
        {
            "__key__": "sample_b",
            "__url__": "gs://bucket/source-b.tar",
            "dataset_name": "source_b",
            "feats": torch.rand(2, 4),  # [N,C]
            "coords": torch.randint(0, 4, (2, 4)),  # [N,4]
            "text_inputs": torch.randint(1, 1000, (20,)),  # [S]
            "text_targets": torch.randint(1, 1000, (20,)),  # [S]
            "image_patch_indices": torch.arange(2),  # [N]
            "image_token_counts_by_visual": [2],
            "image_token_block_counts_by_visual": [[1, 1]],
            "image_token_block_prefixes_by_visual": [["<0.0 seconds>", "<0.5 seconds>"]],
            "visual_media_types": ["video"],
        },
        {
            "__key__": "sample_c",
            "__url__": "gs://bucket/source-c.tar",
            "dataset_name": "source_c",
            "feats": torch.rand(2, 4),  # [N,C]
            "coords": torch.randint(0, 4, (2, 4)),  # [N,4]
            "text_inputs": torch.randint(1, 1000, (40,)),  # [S]
            "text_targets": torch.randint(1, 1000, (40,)),  # [S]
            "image_patch_indices": torch.arange(2),  # [N]
            "image_token_counts_by_visual": [1, 1],
            "image_token_block_counts_by_visual": [[1], [1]],
            "image_token_block_prefixes_by_visual": [[""], [""]],
            "visual_media_types": ["image", "image"],
        },
    ]

    result = collate_fn(batch)

    assert result["packed_sample_keys"] == [["sample_a", "sample_b"], ["sample_c"]]
    assert result["packed_source_urls"] == [
        ["gs://bucket/source-a.tar", "gs://bucket/source-b.tar"],
        ["gs://bucket/source-c.tar"],
    ]
    assert result["packed_dataset_names"] == [["source_a", "source_b"], ["source_c"]]
    assert result["packed_image_token_counts_by_visual"] == [[[1, 1], [2]], [[1, 1]]]
    assert result["packed_image_token_block_counts_by_visual"] == [
        [[[1], [1]], [[1, 1]]],
        [[[1], [1]]],
    ]
    assert result["packed_image_token_block_prefixes_by_visual"] == [
        [[[""], [""]], [["<0.0 seconds>", "<0.5 seconds>"]]],
        [[[""], [""]]],
    ]
    assert result["packed_visual_media_types"] == [
        [["image", "image"], ["video"]],
        [["image", "image"]],
    ]
    assert torch.all(result["segment_ids"][0, :40] == 0)
    assert torch.all(result["segment_ids"][0, 40:60] == 1)
    assert torch.all(result["segment_ids"][1, :40] == 0)


def test_sparse_pack_collate_fn_counts_skipped_oversized_samples_as_dropped() -> None:
    """Packed collate stats should not count skipped oversized rows as used."""
    import importlib.util

    # Declared test adaptation (MR-O Q-50, RF-056-VR-GAP): the subject is located from this file, so the lookup
    # holds for any working directory and in the assembled layout; the legacy literal is repository-root relative.
    module_path = Path(__file__).resolve().parents[1] / "collate.py"
    spec = importlib.util.spec_from_file_location("collate_under_test", module_path)
    assert spec is not None
    assert spec.loader is not None
    collate_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collate_module)
    get_sparse_pack_collate_fn = collate_module.get_sparse_pack_collate_fn

    def _make_sample(key: str, seq_len: int) -> dict[str, object]:
        feats = torch.rand(2, 4)  # [N,C]
        coords = torch.zeros(2, 4, dtype=torch.int32)  # [N,4]
        text_inputs = torch.arange(seq_len, dtype=torch.long)  # [S]
        text_targets = torch.arange(seq_len, dtype=torch.long)  # [S]
        image_patch_indices = torch.arange(2, dtype=torch.long)  # [N]
        return {
            "__key__": key,
            "feats": feats,
            "coords": coords,
            "text_inputs": text_inputs,
            "text_targets": text_targets,
            "image_patch_indices": image_patch_indices,
        }

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=64,
        packed_batch_size=2,
        pad_token_id=0,
        output_segment_ids=True,
        pad_to_max_seq_len=False,
    )
    batch = [
        _make_sample("fit_a", 64),
        _make_sample("oversized", 65),
        _make_sample("fit_b", 32),
    ]

    result = collate_fn(batch)

    assert result["packed_sample_keys"] == [["fit_a"], ["fit_b"]]
    assert result["collate_raw_samples"].item() == 3
    assert result["collate_used_samples"].item() == 2
    assert result["collate_dropped_samples"].item() == 1
    assert result["collate_sample_utilization"].item() == pytest.approx(2 / 3)
    assert result["collate_output_groups"].item() == 2


def test_sparse_pack_collate_fn_opt_in_legacy_fixed_length_padding() -> None:
    """Packed collate should reproduce the legacy max-seq-len behavior when requested."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    collate_fn = get_sparse_pack_collate_fn(
        max_seq_len=64,
        packed_batch_size=2,
        pad_token_id=0,
        output_segment_ids=True,
        pad_to_max_seq_len=True,
    )
    batch = [
        {
            "feats": torch.rand(4, 768),
            "coords": torch.randint(0, 4, (4, 4)),
            "text_inputs": torch.randint(1, 1000, (40,)),
            "text_targets": torch.randint(1, 1000, (40,)),
            "image_patch_indices": torch.arange(4),
        },
        {
            "feats": torch.rand(4, 768),
            "coords": torch.randint(0, 4, (4, 4)),
            "text_inputs": torch.randint(1, 1000, (20,)),
            "text_targets": torch.randint(1, 1000, (20,)),
            "image_patch_indices": torch.arange(4),
        },
        {
            "feats": torch.rand(4, 768),
            "coords": torch.randint(0, 4, (4, 4)),
            "text_inputs": torch.randint(1, 1000, (40,)),
            "text_targets": torch.randint(1, 1000, (40,)),
            "image_patch_indices": torch.arange(4),
        },
    ]

    result = collate_fn(batch)

    assert result["text_inputs"].shape == (2, 64)
    assert result["segment_ids"].shape == (2, 64)
    assert torch.all(result["segment_ids"][0, 60:] == -1)
    assert torch.all(result["segment_ids"][1, 40:] == -1)
    valid_image_patch_indices = result["image_patch_indices"][result["image_patch_indices"] >= 0]
    assert torch.any(valid_image_patch_indices == 64), "Legacy mode should offset by max_seq_len"


def test_sparse_pack_collate_preserves_no_replace_sample_state() -> None:
    """Packed VQA batches should expose no-replace worker state to checkpoint callbacks."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    sample = {
        "feats": torch.zeros((1, 4)),
        "coords": torch.zeros((1, 4), dtype=torch.long),
        "text_inputs": torch.tensor([1, 2], dtype=torch.long),
        "text_targets": torch.tensor([1, 2], dtype=torch.long),
        "image_patch_indices": torch.tensor([0], dtype=torch.long),
        "sample_rank": 0,
        "sample_worker_id": 1,
        "sample_epoch": 2,
        "sample_index": 3,
        "sample_resume_anchor_epoch": 1,
        "sample_resume_anchor_index": 4,
        "sample_resume_anchor_sample_offset": 2,
        "sample_stream_name": "stream_a",
        "sample_topology_fingerprint": "fingerprint",
    }
    collate_fn = get_sparse_pack_collate_fn(max_seq_len=8, packed_batch_size=1, pad_to_max_seq_len=False)
    batch = collate_fn([sample])

    assert batch["sample_worker_id"].tolist() == [1]
    assert batch["sample_epoch"].tolist() == [2]
    assert batch["sample_index"].tolist() == [3]
    assert batch["sample_resume_anchor_epoch"].tolist() == [1]
    assert batch["sample_resume_anchor_index"].tolist() == [4]
    assert batch["sample_resume_anchor_sample_offset"].tolist() == [2]
    assert batch["sample_stream_name"] == ["stream_a"]
    assert batch["sample_topology_fingerprint"] == ["fingerprint"]


def test_sparse_pack_collate_advances_state_for_every_consumed_raw_sample() -> None:
    """Packing must checkpoint rows consumed from the loader even when only one row fits."""
    from cosmos_framework.data.tokenizer.visual.collate import get_sparse_pack_collate_fn

    samples = []
    for sample_index in range(1, 5):
        samples.append(
            {
                "feats": torch.zeros((1, 4)),
                "coords": torch.zeros((1, 4), dtype=torch.long),
                "text_inputs": torch.full((4,), sample_index, dtype=torch.long),
                "text_targets": torch.full((4,), sample_index, dtype=torch.long),
                "image_patch_indices": torch.tensor([0], dtype=torch.long),
                "sample_rank": 0,
                "sample_worker_id": 1,
                "sample_epoch": 2,
                "sample_index": sample_index,
                "sample_resume_anchor_epoch": 2,
                "sample_resume_anchor_index": 7,
                "sample_resume_anchor_sample_offset": 3,
                "sample_stream_name": "stream_a",
                "sample_topology_fingerprint": "fingerprint",
            }
        )

    collate_fn = get_sparse_pack_collate_fn(max_seq_len=4, packed_batch_size=1, pad_to_max_seq_len=False)
    batch = collate_fn(samples)

    assert batch["collate_raw_samples"].item() == 4
    assert batch["collate_used_samples"].item() == 1
    assert batch["sample_index"].tolist() == [1, 2, 3, 4]
    assert batch["sample_resume_anchor_index"].tolist() == [7, 7, 7, 7]
    assert batch["sample_resume_anchor_sample_offset"].tolist() == [3, 3, 3, 3]
