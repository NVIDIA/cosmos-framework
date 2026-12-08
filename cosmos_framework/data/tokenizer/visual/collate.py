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

"""Collate functions for sparse tensor batching.

Provides collation utilities for batching sparse tensors from WebDataset:
- sparse_stack_collate_fn: Standard stacking with batch index prepended to coords
- sparse_pack_collate_fn: Sequence packing for variable-length sequences
"""

import copy
from typing import Any, Callable

import torch

PACKED_TEXT_SEGMENT_LENGTHS_KEY = "_tokenizer_packed_text_segment_lengths"
PACKED_TEXT_WORK_COUNTS_KEY = "_tokenizer_packed_text_work_counts"
_NO_REPLACE_SAMPLE_STATE_TENSOR_KEYS = (
    "sample_rank",
    "sample_worker_id",
    "sample_epoch",
    "sample_index",
    "sample_resume_anchor_epoch",
    "sample_resume_anchor_index",
    "sample_resume_anchor_sample_offset",
)
_NO_REPLACE_SAMPLE_STATE_LIST_KEYS = ("sample_stream_name", "sample_topology_fingerprint")
_SIGNED_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)


def _build_packed_text_work_counts(segment_lengths_by_row: list[list[int]]) -> dict[str, int]:
    """Build compact host-side work counts for packed NATTEN and SDPA execution."""
    natten_compute_tokens = 0
    natten_attention_pairs = 0
    sdpa_compute_tokens = 0
    sdpa_attention_pairs = 0
    for segment_lengths in segment_lengths_by_row:
        if not segment_lengths:
            continue
        natten_compute_tokens += sum(segment_lengths)
        natten_attention_pairs += sum(length * (length + 1) // 2 for length in segment_lengths)
        max_segment_length = max(segment_lengths)
        sdpa_compute_tokens += len(segment_lengths) * max_segment_length
        sdpa_attention_pairs += len(segment_lengths) * max_segment_length * (max_segment_length + 1) // 2
    return {
        "natten_compute_tokens": natten_compute_tokens,
        "natten_attention_pairs": natten_attention_pairs,
        "sdpa_compute_tokens": sdpa_compute_tokens,
        "sdpa_attention_pairs": sdpa_attention_pairs,
    }


def _build_standard_text_work_counts(
    text_inputs: torch.Tensor,
    pad_token_id: int,
) -> dict[str, int]:  # text_inputs: [B,S]
    """Build work counts matching the standard decoder's common-tail trim.

    Without segment IDs the wrapper bypasses its packed backend, so both
    backend keys intentionally describe the same standard decoder execution.
    """
    if text_inputs.ndim != 2:
        raise ValueError(f"Standard text work counts require [B,S] inputs, got {tuple(text_inputs.shape)}.")
    batch_size = int(text_inputs.shape[0])
    if batch_size == 0:
        return _build_packed_text_work_counts([])

    valid_token_mask = text_inputs != pad_token_id  # [B,S]
    valid_lengths = valid_token_mask.sum(dim=1)  # [B]
    effective_seq_len = max(int(valid_lengths.max().item()), 1)
    compute_tokens = batch_size * effective_seq_len
    attention_pairs = batch_size * effective_seq_len * (effective_seq_len + 1) // 2
    return {
        "natten_compute_tokens": compute_tokens,
        "natten_attention_pairs": attention_pairs,
        "sdpa_compute_tokens": compute_tokens,
        "sdpa_attention_pairs": attention_pairs,
    }


def _build_collate_stats_tensor_dict(
    *,
    raw_samples: int,
    used_samples: int,
    output_groups: int,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Build metadata that exposes collate utilization to the training loop."""
    if device is None:
        device = torch.device("cpu")
    dropped_samples = raw_samples - used_samples
    utilization = float(used_samples) / float(raw_samples) if raw_samples > 0 else 0.0
    return {
        "collate_raw_samples": torch.tensor(raw_samples, dtype=torch.float32, device=device),
        "collate_used_samples": torch.tensor(used_samples, dtype=torch.float32, device=device),
        "collate_dropped_samples": torch.tensor(dropped_samples, dtype=torch.float32, device=device),
        "collate_sample_utilization": torch.tensor(utilization, dtype=torch.float32, device=device),
        "collate_output_groups": torch.tensor(output_groups, dtype=torch.float32, device=device),
    }


def _build_sample_state_tensor_dict(
    samples: list[dict],
    device: torch.device | None = None,
) -> dict[str, torch.Tensor | list[str]]:
    """Build no-replace dataloader state tensors for consumed samples."""
    result: dict[str, torch.Tensor | list[str]] = {}
    if len(samples) == 0:
        return result
    if device is None:
        device = torch.device("cpu")
    for key in _NO_REPLACE_SAMPLE_STATE_TENSOR_KEYS:
        if not all(key in sample for sample in samples):
            continue
        result[key] = torch.tensor([int(sample[key]) for sample in samples], dtype=torch.long, device=device)  # [N]
    for key in _NO_REPLACE_SAMPLE_STATE_LIST_KEYS:
        if not all(key in sample for sample in samples):
            continue
        result[key] = [str(sample[key]) for sample in samples]
    return result


def replace_sparse_collate_consumption_metadata(
    result: dict[str, Any],
    raw_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Bind one packed result to the exact upstream rows it consumed.

    A worker-side packer may reject or defer raw rows before calling the tensor
    collator. The tensor payload must retain its realized utilization, while
    checkpoint replay must advance over every raw row actually consumed. This
    helper replaces only those accounting fields and leaves model inputs
    unchanged.
    """
    used_value = result.get("collate_used_samples")
    output_groups_value = result.get("collate_output_groups")
    if not isinstance(used_value, torch.Tensor) or used_value.numel() != 1:
        raise TypeError("Sparse collate result must contain scalar collate_used_samples metadata.")
    if not isinstance(output_groups_value, torch.Tensor) or output_groups_value.numel() != 1:
        raise TypeError("Sparse collate result must contain scalar collate_output_groups metadata.")
    used_samples = int(used_value.detach().cpu().item())  # []
    output_groups = int(output_groups_value.detach().cpu().item())  # []
    if not 0 <= used_samples <= len(raw_samples):
        raise ValueError(
            "Sparse collate used-sample count exceeds its exact consumed rows: "
            f"used={used_samples}, raw={len(raw_samples)}."
        )
    if output_groups < 0:
        raise ValueError(f"Sparse collate output-group count must be nonnegative, got {output_groups}.")

    for key in (*_NO_REPLACE_SAMPLE_STATE_TENSOR_KEYS, *_NO_REPLACE_SAMPLE_STATE_LIST_KEYS):
        result.pop(key, None)
    stats_device = result["coords"].device if isinstance(result.get("coords"), torch.Tensor) else None
    result.update(
        _build_collate_stats_tensor_dict(
            raw_samples=len(raw_samples),
            used_samples=used_samples,
            output_groups=output_groups,
            device=stats_device,
        )
    )
    result.update(_build_sample_state_tensor_dict(raw_samples, device=stats_device))
    return result


def _sample_metadata_value(sample: dict, key: str) -> str | None:
    """Return a display-safe metadata value from one sample."""
    if key not in sample or sample[key] is None:
        return None
    return str(sample[key])


def _validate_text_token_ids(
    *,
    text_inputs: torch.Tensor,
    text_targets: torch.Tensor,
    text_vocab_size: int | None,
    packed_sample_keys: list[list[str | None]],
    packed_source_urls: list[list[str | None]],
) -> None:  # text_inputs: [B,S], text_targets: [B,S]
    """Reject embedding or loss token IDs outside the decoder vocabulary on the host."""
    if text_vocab_size is None:
        return
    if isinstance(text_vocab_size, bool) or not isinstance(text_vocab_size, int) or text_vocab_size <= 0:
        raise ValueError(f"text_vocab_size must be a positive integer or None, got {text_vocab_size!r}.")
    if text_inputs.device.type != "cpu":
        raise ValueError("Packed text-token validation must run on CPU tensors before device transfer.")
    if text_inputs.ndim != 2:
        raise ValueError(f"Packed text inputs must be two-dimensional, got shape {tuple(text_inputs.shape)}.")
    if text_inputs.dtype not in _SIGNED_INTEGER_DTYPES:
        raise TypeError(f"Packed text inputs must use a signed integer dtype, got {text_inputs.dtype}.")
    if text_targets.device.type != "cpu":
        raise ValueError("Packed text-target validation must run on CPU tensors before device transfer.")
    if text_targets.shape != text_inputs.shape:
        raise ValueError(
            "Packed text inputs and targets must have equal shapes, "
            f"got {tuple(text_inputs.shape)} and {tuple(text_targets.shape)}."
        )
    if text_targets.dtype not in _SIGNED_INTEGER_DTYPES:
        raise TypeError(f"Packed text targets must use a signed integer dtype, got {text_targets.dtype}.")

    invalid_input_token_mask = (text_inputs < 0) | (text_inputs >= text_vocab_size)  # [B,S]
    invalid_target_token_mask = (text_targets != -100) & (  # [B,S]
        (text_targets < 0) | (text_targets >= text_vocab_size)
    )
    token_fields = (
        ("input", text_inputs, invalid_input_token_mask),
        ("target", text_targets, invalid_target_token_mask),
    )
    for field_name, token_ids, invalid_token_mask in token_fields:  # token_ids, invalid_token_mask: [B,S]
        invalid_positions = invalid_token_mask.nonzero(as_tuple=False)  # [N_invalid,2]
        if invalid_positions.numel() == 0:
            continue

        first_invalid_position = invalid_positions[0]  # [2]
        packed_row = int(first_invalid_position[0].item())
        token_position = int(first_invalid_position[1].item())
        invalid_token_id = int(token_ids[packed_row, token_position].item())
        row_sample_keys = packed_sample_keys[packed_row] if packed_row < len(packed_sample_keys) else []
        row_source_urls = packed_source_urls[packed_row] if packed_row < len(packed_source_urls) else []
        raise ValueError(
            f"Packed text {field_name} token ID {invalid_token_id} at row {packed_row}, position {token_position} "
            f"is outside the decoder vocabulary [0, {text_vocab_size}); sample_keys={row_sample_keys!r}, "
            f"source_urls={row_source_urls!r}."
        )


def _validate_and_compact_image_patch_indices(
    *,
    text_inputs: torch.Tensor,
    image_patch_indices: torch.Tensor,
    vision_token_id: int | tuple[int, ...] | list[int] | None,
) -> torch.Tensor:  # text_inputs: [B,S], image_patch_indices: [N_padded], returns: [N]
    """Validate packed visual-token indices on the host and remove padding sentinels."""
    if text_inputs.device.type != "cpu" or image_patch_indices.device.type != "cpu":
        raise ValueError("Packed visual-token validation must run on CPU tensors before device transfer.")
    if text_inputs.ndim != 2:
        raise ValueError(f"Packed text inputs must be two-dimensional, got shape {tuple(text_inputs.shape)}.")
    if image_patch_indices.ndim != 1:
        raise ValueError(f"Image patch indices must be one-dimensional, got shape {tuple(image_patch_indices.shape)}.")
    if image_patch_indices.dtype not in _SIGNED_INTEGER_DTYPES:
        raise TypeError(f"Image patch indices must use a signed integer dtype, got {image_patch_indices.dtype}.")

    invalid_padding_mask = image_patch_indices < -1  # [N_padded]
    if bool(invalid_padding_mask.any().item()):
        raise ValueError("Image patch indices may use only -1 as a padding sentinel.")

    valid_indices = image_patch_indices[image_patch_indices >= 0]  # [N]
    if valid_indices.numel() > 0:
        out_of_range_mask = valid_indices >= text_inputs.numel()  # [N]
        if bool(out_of_range_mask.any().item()):
            raise ValueError(f"Image patch indices must be in range [0, {text_inputs.numel()}), excluding -1 padding.")
        if torch.unique(valid_indices).numel() != valid_indices.numel():
            raise ValueError("Image patch indices must not contain duplicate valid indices.")
        if valid_indices.numel() > 1:
            non_increasing_mask = valid_indices[1:] <= valid_indices[:-1]  # [N-1]
            if bool(non_increasing_mask.any().item()):
                raise ValueError("Valid image patch indices must be strictly increasing to preserve feature order.")

    if vision_token_id is not None:
        vision_token_ids = (vision_token_id,) if isinstance(vision_token_id, int) else vision_token_id
        if not vision_token_ids or any(
            isinstance(token_id, bool) or not isinstance(token_id, int) for token_id in vision_token_ids
        ):
            raise ValueError("Vision placeholder token IDs must be a non-empty collection of integers.")
        if len(set(vision_token_ids)) != len(vision_token_ids):
            raise ValueError(f"Vision placeholder token IDs must be unique, got {vision_token_ids!r}.")
        flat_text_inputs = text_inputs.reshape(-1)  # [B*S]
        vision_placeholder_mask = torch.zeros_like(flat_text_inputs, dtype=torch.bool)  # [B*S]
        for token_id in vision_token_ids:
            vision_placeholder_mask |= flat_text_inputs == token_id  # [B*S]
        vision_placeholder_count = int(torch.count_nonzero(vision_placeholder_mask).item())
        if vision_placeholder_count != valid_indices.numel():
            raise ValueError(
                "Visual placeholder/index coverage must be one-to-one: "
                f"got {vision_placeholder_count} vision placeholders and {valid_indices.numel()} valid indices."
            )
        if valid_indices.numel() > 0:
            target_token_ids = flat_text_inputs[valid_indices.to(dtype=torch.long)]  # [N]
            valid_target_mask = torch.zeros_like(target_token_ids, dtype=torch.bool)  # [N]
            for token_id in vision_token_ids:
                valid_target_mask |= target_token_ids == token_id  # [N]
            if not bool(valid_target_mask.all().item()):
                raise ValueError("Every image patch index must target an allowed vision placeholder token.")

    return valid_indices.to(dtype=torch.long).contiguous()  # [N]


def _validate_visual_media_token_identity(
    *,
    text_inputs: torch.Tensor,
    image_patch_indices: torch.Tensor,
    image_token_counts_by_visual: list[int],
    visual_media_types: list[str],
    vision_token_id_by_media_type: dict[str, int] | None,
) -> None:  # text_inputs: [S], image_patch_indices: [N_padded]
    """Require each visual's indexed placeholders to match its declared media type."""
    if vision_token_id_by_media_type is None:
        return
    if set(vision_token_id_by_media_type) != {"image", "video"}:
        raise ValueError(
            "Distinct-media placeholder validation requires exactly image and video token IDs, "
            f"got {vision_token_id_by_media_type!r}."
        )
    if any(
        isinstance(token_id, bool) or not isinstance(token_id, int)
        for token_id in vision_token_id_by_media_type.values()
    ):
        raise ValueError("Distinct-media placeholder token IDs must be integers.")
    if len(set(vision_token_id_by_media_type.values())) != len(vision_token_id_by_media_type):
        raise ValueError(f"Distinct-media placeholder token IDs must be unique, got {vision_token_id_by_media_type!r}.")
    if len(image_token_counts_by_visual) != len(visual_media_types):
        raise ValueError(
            "Visual token-count/media-type metadata must have equal lengths: "
            f"{len(image_token_counts_by_visual)} != {len(visual_media_types)}."
        )
    if any(token_count <= 0 for token_count in image_token_counts_by_visual):
        raise ValueError(f"Visual token counts must be positive, got {image_token_counts_by_visual!r}.")

    normalized_media_types = [media_type.strip().lower() for media_type in visual_media_types]
    invalid_media_types = sorted(set(normalized_media_types) - set(vision_token_id_by_media_type))
    if invalid_media_types:
        raise ValueError(f"Unsupported visual media types for placeholder validation: {invalid_media_types!r}.")

    valid_indices = _validate_and_compact_image_patch_indices(
        text_inputs=text_inputs.unsqueeze(0),  # [1,S]
        image_patch_indices=image_patch_indices,
        vision_token_id=tuple(vision_token_id_by_media_type.values()),
    )  # [N]
    expected_token_count = sum(image_token_counts_by_visual)
    if expected_token_count != valid_indices.numel():
        raise ValueError(
            "Per-visual token counts must cover every valid image patch index: "
            f"{expected_token_count} != {valid_indices.numel()}."
        )

    target_token_ids = text_inputs.index_select(0, valid_indices)  # [N]
    visual_offset = 0
    for visual_index, (token_count, media_type) in enumerate(
        zip(image_token_counts_by_visual, normalized_media_types, strict=True)
    ):
        expected_token_id = vision_token_id_by_media_type[media_type]
        visual_token_ids = target_token_ids[visual_offset : visual_offset + token_count]  # [N_visual]
        if not bool((visual_token_ids == expected_token_id).all().item()):
            actual_token_ids = sorted(set(int(token_id) for token_id in visual_token_ids.tolist()))
            raise ValueError(
                f"Visual {visual_index} declares media type {media_type!r} and requires placeholder token ID "
                f"{expected_token_id}, got {actual_token_ids!r}."
            )
        visual_offset += token_count


def get_sparse_stack_collate_fn(
    collate_keys: list[str] | None = None,
    concat_keys: list[str] | None = None,
    max_seq_len: int = -1,
) -> Callable:
    """Get collate function that stacks tensors and concatenates sparse tensors.

    Args:
        collate_keys: Keys to stack into batch dimension. Default: ["text_inputs", "text_targets"]
        concat_keys: Keys to concatenate (for sparse tensors). Default: ["feats", "coords"]
        max_seq_len: Maximum total sequence length for concat keys. Samples are dropped
                     if adding them would exceed this limit. -1 means no limit.

    Returns:
        Collate function for PyTorch DataLoader.

    Note:
        For "coords" key, batch index is prepended as the first column:
        (N, 4) -> (N, 5) with format [batch_idx, T, H, W, Z]
    """
    if collate_keys is None:
        collate_keys = []
    if concat_keys is None:
        concat_keys = ["feats", "coords"]

    def build_empty_collated_batch(raw_batch: list[dict]) -> dict:
        """Build a structured empty batch that preserves the expected keys."""
        collated: dict[str, torch.Tensor | list[str]] = {}
        if len(raw_batch) == 0:
            return collated

        sample = raw_batch[0]
        if "__key__" in collate_keys and "__key__" in sample:
            collated["__key__"] = []

        for key in collate_keys:
            if key == "__key__" or key not in sample:
                continue
            sample_value = sample[key]
            if isinstance(sample_value, torch.Tensor):
                collated[key] = sample_value.new_empty((0, *sample_value.shape))

        for key in concat_keys:
            if key not in sample:
                continue
            sample_value = sample[key]
            if not isinstance(sample_value, torch.Tensor):
                continue
            if key == "coords":
                collated[key] = sample_value.new_empty((0, sample_value.shape[1] + 1))
            else:
                collated[key] = sample_value.new_empty((0, *sample_value.shape[1:]))

        return collated

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Collate function for sparse tensor batches.

        Args:
            batch: List of sample dictionaries.

        Returns:
            Collated dictionary with stacked/concatenated tensors.
        """
        raw_sample_count = len(batch)
        raw_batch = batch
        collated = {}
        to_be_collated = list(copy.deepcopy(collate_keys))

        # Limit batch size based on max_seq_len
        if max_seq_len > 0:
            filtered_batch = []
            batch_token_len = 0
            for sample in batch:
                sample_token_len = sample["coords"].shape[0]
                if sample_token_len > max_seq_len:
                    continue
                if batch_token_len + sample_token_len > max_seq_len:
                    break
                filtered_batch.append(sample)
                batch_token_len += sample_token_len
            batch = filtered_batch

        if len(batch) == 0:
            empty_collated = build_empty_collated_batch(raw_batch)
            empty_stats = _build_collate_stats_tensor_dict(
                raw_samples=raw_sample_count,
                used_samples=0,
                output_groups=0,
            )
            empty_collated.update(empty_stats)
            empty_collated.update(_build_sample_state_tensor_dict(raw_batch))
            return empty_collated

        # Handle __key__ separately
        if "__key__" in collate_keys:
            collated["__key__"] = [sample["__key__"] for sample in batch]
            to_be_collated.remove("__key__")

        # Stack regular tensors
        for key in to_be_collated:
            if key in batch[0]:
                collated[key] = torch.stack([sample[key] for sample in batch])

        # Concatenate sparse tensors
        for key in concat_keys:
            if key not in batch[0]:
                continue

            if key == "coords":
                # Prepend batch index as first column
                coords_list = []
                for sample_i, sample in enumerate(batch):
                    batch_indices = torch.full(
                        (sample[key].shape[0], 1),
                        sample_i,
                        dtype=sample[key].dtype,
                        device=sample[key].device,
                    )
                    coords_with_batch = torch.cat([batch_indices, sample[key]], dim=1)
                    coords_list.append(coords_with_batch)
                collated[key] = torch.cat(coords_list, dim=0)
            else:
                collated[key] = torch.cat([sample[key] for sample in batch], dim=0)

        stats_device = collated["coords"].device if "coords" in collated else None
        collated.update(
            _build_collate_stats_tensor_dict(
                raw_samples=raw_sample_count,
                used_samples=len(batch),
                output_groups=len(batch),
                device=stats_device,
            )
        )
        collated.update(_build_sample_state_tensor_dict(raw_batch, device=stats_device))

        return collated

    return collate_fn


def get_sparse_pack_collate_fn(
    max_seq_len: int,
    packed_batch_size: int = 1,
    pad_token_id: int = 0,
    vision_token_id: int | tuple[int, ...] | list[int] | None = None,
    vision_token_id_by_media_type: dict[str, int] | None = None,
    output_position_ids: bool = False,
    output_segment_ids: bool = False,
    pad_to_max_seq_len: bool = True,
    text_vocab_size: int | None = None,
) -> Callable:
    """Get packing collate function for variable-length sequences.

    Packs multiple samples into bounded-length sequences for efficient training.

    Args:
        max_seq_len: Maximum sequence length for packing.
        packed_batch_size: Number of packed sequences to create.
        pad_token_id: Token ID for padding.
        vision_token_id: One vision placeholder token ID or a collection of
            distinct media token IDs. When provided, require exact one-to-one
            coverage between placeholders and image patch indices.
        vision_token_id_by_media_type: Optional distinct ``image``/``video``
            placeholder mapping. When provided, require every visual's indexed
            tokens to agree with its preserved media type.
        output_position_ids: Whether to output position_ids.
        output_segment_ids: Whether to output segment_ids.
        pad_to_max_seq_len: Whether to preserve the legacy fixed-length behavior
            where every non-empty packed group is padded to ``max_seq_len``.
        text_vocab_size: Decoder embedding vocabulary size. When provided,
            reject negative and out-of-range input IDs on the host.

    Returns:
        Collate function that packs samples into bounded-length sequences.

    Output format:
        - feats: [total_patches, feat_dim]
        - coords: [total_patches, 5] with batch index
        - text_inputs: [packed_batch_size, packed_seq_len]
        - text_targets: [packed_batch_size, packed_seq_len]
        - image_patch_indices: [total_pooled_patches], validated and without padding sentinels
        - segment_ids: [packed_batch_size, packed_seq_len] (optional)
        - position_ids: [packed_batch_size, packed_seq_len] (optional)

    Notes:
        Each packed group is always capped by ``max_seq_len``.
        When ``pad_to_max_seq_len=True`` (default), every non-empty packed group is
        padded all the way to ``max_seq_len`` to preserve the legacy fixed-length
        behavior.
        When ``pad_to_max_seq_len=False``, non-empty groups keep their realized
        packed length and we only pad across emitted packed groups so the returned
        tensors remain rectangular.
    """
    if vision_token_id_by_media_type is not None:
        if vision_token_id is None:
            raise ValueError("Distinct-media placeholder mapping requires vision_token_id coverage validation.")
        configured_vision_token_ids = (vision_token_id,) if isinstance(vision_token_id, int) else vision_token_id
        if set(configured_vision_token_ids) != set(vision_token_id_by_media_type.values()):
            raise ValueError(
                "Vision placeholder token union must match the distinct-media mapping: "
                f"{configured_vision_token_ids!r} != {vision_token_id_by_media_type!r}."
            )

    def _pad_to_length(x: torch.Tensor, target_len: int, pad_value: int) -> torch.Tensor:
        if x.shape[0] == target_len:
            return x
        return torch.nn.functional.pad(x, (0, target_len - x.shape[0]), value=pad_value)

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Pack samples into fixed-length sequences."""
        raw_sample_count = len(batch)
        raw_batch = batch
        packed_batches = []
        batch_idx = 0
        used_samples: list[dict] = []

        for _ in range(packed_batch_size):
            if batch_idx >= len(batch):
                break

            # Initialize accumulators
            packed_feats = []
            packed_coords = []
            packed_text_inputs = []
            packed_text_targets = []
            packed_image_patch_indices = []
            packed_segment_ids = [] if output_segment_ids else None
            packed_position_ids = [] if output_position_ids else None
            packed_sample_keys: list[str | None] = []
            packed_source_urls: list[str | None] = []
            packed_dataset_names: list[str | None] = []
            packed_image_token_counts_by_visual: list[list[int]] = []
            packed_image_token_block_counts_by_visual: list[list[list[int]]] = []
            packed_image_token_block_prefixes_by_visual: list[list[list[str]]] = []
            packed_visual_media_types: list[list[str]] = []
            packed_segment_lengths: list[int] = []

            current_length = 0
            segment_id = 0

            # Pack samples until max_seq_len
            while batch_idx < len(batch) and current_length < max_seq_len:
                sample = batch[batch_idx]

                text_inputs = sample["text_inputs"]
                text_targets = sample["text_targets"]
                sample_len = len(text_inputs)

                # Check if sample fits
                if current_length + sample_len > max_seq_len:
                    if current_length == 0:
                        # Sample too large, skip
                        batch_idx += 1
                        continue
                    else:
                        # Stop packing
                        break

                remain_length = max_seq_len - current_length
                sample_len = min(remain_length, sample_len)

                # Add text
                packed_text_inputs.append(text_inputs[:sample_len])
                packed_text_targets.append(text_targets[:sample_len])
                packed_sample_keys.append(_sample_metadata_value(sample, "__key__"))
                packed_source_urls.append(_sample_metadata_value(sample, "__url__"))
                packed_dataset_names.append(_sample_metadata_value(sample, "dataset_name"))
                sample_image_token_counts_by_visual = [
                    int(token_count) for token_count in sample.get("image_token_counts_by_visual", ())
                ]
                sample_visual_media_types = [str(media_type) for media_type in sample.get("visual_media_types", ())]
                if "image_patch_indices" in sample:
                    _validate_visual_media_token_identity(
                        text_inputs=text_inputs,
                        image_patch_indices=sample["image_patch_indices"],
                        image_token_counts_by_visual=sample_image_token_counts_by_visual,
                        visual_media_types=sample_visual_media_types,
                        vision_token_id_by_media_type=vision_token_id_by_media_type,
                    )
                elif vision_token_id_by_media_type is not None and (
                    sample_image_token_counts_by_visual or sample_visual_media_types
                ):
                    raise ValueError("Visual media metadata requires image_patch_indices in distinct-media mode.")
                packed_image_token_counts_by_visual.append(sample_image_token_counts_by_visual)
                packed_image_token_block_counts_by_visual.append(
                    [
                        [int(token_count) for token_count in visual_block_counts]
                        for visual_block_counts in sample.get("image_token_block_counts_by_visual", ())
                    ]
                )
                packed_image_token_block_prefixes_by_visual.append(
                    [
                        [str(prefix) for prefix in visual_block_prefixes]
                        for visual_block_prefixes in sample.get("image_token_block_prefixes_by_visual", ())
                    ]
                )
                packed_visual_media_types.append(sample_visual_media_types)
                packed_segment_lengths.append(sample_len)
                used_samples.append(sample)

                # Add feats and coords with batch/segment index
                feats = sample["feats"]
                coords = sample["coords"]

                batch_indices = torch.full(
                    (coords.shape[0], 1),
                    segment_id,
                    dtype=coords.dtype,
                    device=coords.device,
                )
                coords_with_batch = torch.cat([batch_indices, coords], dim=1)

                packed_feats.append(feats)
                packed_coords.append(coords_with_batch)

                # Add image_patch_indices with offset
                if "image_patch_indices" in sample:
                    img_indices = sample["image_patch_indices"]
                    adjusted_indices = img_indices.clone()
                    valid_mask = img_indices >= 0
                    adjusted_indices[valid_mask] = img_indices[valid_mask] + current_length
                    packed_image_patch_indices.append(adjusted_indices)

                # Add segment/position IDs
                if output_segment_ids:
                    segment_ids = torch.full((sample_len,), segment_id, dtype=torch.long)
                    packed_segment_ids.append(segment_ids)

                if output_position_ids:
                    position_ids = torch.arange(sample_len, dtype=torch.long)
                    packed_position_ids.append(position_ids)

                current_length += sample_len
                segment_id += 1
                batch_idx += 1

            # Concatenate packed elements
            if len(packed_text_inputs) > 0:
                packed_text_inputs_tensor = torch.cat(packed_text_inputs, dim=0)
                packed_text_targets_tensor = torch.cat(packed_text_targets, dim=0)

                if output_segment_ids:
                    packed_segment_ids_tensor = torch.cat(packed_segment_ids, dim=0)
                if output_position_ids:
                    packed_position_ids_tensor = torch.cat(packed_position_ids, dim=0)

                if pad_to_max_seq_len:
                    packed_text_inputs_tensor = _pad_to_length(packed_text_inputs_tensor, max_seq_len, pad_token_id)
                    packed_text_targets_tensor = _pad_to_length(packed_text_targets_tensor, max_seq_len, -100)
                    if output_segment_ids:
                        packed_segment_ids_tensor = _pad_to_length(packed_segment_ids_tensor, max_seq_len, -1)
                    if output_position_ids:
                        packed_position_ids_tensor = _pad_to_length(packed_position_ids_tensor, max_seq_len, -1)

                # Concatenate feats/coords
                packed_feats_tensor = torch.cat(packed_feats, dim=0) if packed_feats else torch.empty(0, 0)
                packed_coords_tensor = torch.cat(packed_coords, dim=0) if packed_coords else torch.empty(0, 5)
                packed_image_indices_tensor = (
                    torch.cat(packed_image_patch_indices, dim=0)
                    if packed_image_patch_indices
                    else torch.empty(0, dtype=torch.long)
                )

                batch_dict = {
                    "feats": packed_feats_tensor,
                    "coords": packed_coords_tensor,
                    "text_inputs": packed_text_inputs_tensor,
                    "text_targets": packed_text_targets_tensor,
                    "image_patch_indices": packed_image_indices_tensor,
                    "packed_sample_keys": packed_sample_keys,
                    "packed_source_urls": packed_source_urls,
                    "packed_dataset_names": packed_dataset_names,
                    "packed_image_token_counts_by_visual": packed_image_token_counts_by_visual,
                    "packed_image_token_block_counts_by_visual": packed_image_token_block_counts_by_visual,
                    "packed_image_token_block_prefixes_by_visual": packed_image_token_block_prefixes_by_visual,
                    "packed_visual_media_types": packed_visual_media_types,
                    PACKED_TEXT_SEGMENT_LENGTHS_KEY: packed_segment_lengths,
                }

                if output_segment_ids:
                    batch_dict["segment_ids"] = packed_segment_ids_tensor
                if output_position_ids:
                    batch_dict["position_ids"] = packed_position_ids_tensor

                packed_batches.append(batch_dict)

        # Stack packed batches
        if len(packed_batches) == 0:
            result = {
                "feats": torch.empty(0, 0),
                "coords": torch.empty(0, 5),
                "text_inputs": torch.empty(0, max_seq_len, dtype=torch.long),  # [0,T]
                "text_targets": torch.empty(0, max_seq_len, dtype=torch.long),  # [0,T]
                "image_patch_indices": torch.empty(0, dtype=torch.long),  # [0]
                "packed_sample_keys": [],
                "packed_source_urls": [],
                "packed_dataset_names": [],
                "packed_image_token_counts_by_visual": [],
                "packed_image_token_block_counts_by_visual": [],
                "packed_image_token_block_prefixes_by_visual": [],
                "packed_visual_media_types": [],
                PACKED_TEXT_WORK_COUNTS_KEY: _build_packed_text_work_counts([]),
            }
            if output_segment_ids:
                result["segment_ids"] = torch.empty(0, max_seq_len, dtype=torch.long)
                result[PACKED_TEXT_SEGMENT_LENGTHS_KEY] = []
            if output_position_ids:
                result["position_ids"] = torch.empty(0, max_seq_len, dtype=torch.long)
            result.update(
                _build_collate_stats_tensor_dict(
                    raw_samples=raw_sample_count,
                    used_samples=0,
                    output_groups=0,
                )
            )
            result.update(_build_sample_state_tensor_dict(raw_batch))
            return result

        elif len(packed_batches) == 1:
            result = {
                "feats": packed_batches[0]["feats"],
                "coords": packed_batches[0]["coords"],
                "text_inputs": packed_batches[0]["text_inputs"].unsqueeze(0),
                "text_targets": packed_batches[0]["text_targets"].unsqueeze(0),
                "image_patch_indices": packed_batches[0]["image_patch_indices"],
                "packed_sample_keys": [packed_batches[0]["packed_sample_keys"]],
                "packed_source_urls": [packed_batches[0]["packed_source_urls"]],
                "packed_dataset_names": [packed_batches[0]["packed_dataset_names"]],
                "packed_image_token_counts_by_visual": [packed_batches[0]["packed_image_token_counts_by_visual"]],
                "packed_image_token_block_counts_by_visual": [
                    packed_batches[0]["packed_image_token_block_counts_by_visual"]
                ],
                "packed_image_token_block_prefixes_by_visual": [
                    packed_batches[0]["packed_image_token_block_prefixes_by_visual"]
                ],
                "packed_visual_media_types": [packed_batches[0]["packed_visual_media_types"]],
            }
            if output_segment_ids:
                result["segment_ids"] = packed_batches[0]["segment_ids"].unsqueeze(0)
            if output_position_ids:
                result["position_ids"] = packed_batches[0]["position_ids"].unsqueeze(0)
        else:
            # Stack multiple packed batches with adjusted indices
            adjusted_image_indices = []
            adjusted_coords = []
            padded_text_inputs = []
            padded_text_targets = []
            padded_segment_ids = [] if output_segment_ids else None
            padded_position_ids = [] if output_position_ids else None
            stacked_seq_len = (
                max_seq_len if pad_to_max_seq_len else max(int(pb["text_inputs"].shape[0]) for pb in packed_batches)
            )
            cumulative_text_len = 0
            cumulative_segment_id = 0

            for pb in packed_batches:
                padded_text_inputs.append(_pad_to_length(pb["text_inputs"], stacked_seq_len, pad_token_id))
                padded_text_targets.append(_pad_to_length(pb["text_targets"], stacked_seq_len, -100))
                if output_segment_ids:
                    padded_segment_ids.append(_pad_to_length(pb["segment_ids"], stacked_seq_len, -1))
                if output_position_ids:
                    padded_position_ids.append(_pad_to_length(pb["position_ids"], stacked_seq_len, -1))

                indices = pb["image_patch_indices"]
                adjusted_indices = indices.clone()
                valid_mask = indices >= 0
                adjusted_indices[valid_mask] = indices[valid_mask] + cumulative_text_len
                adjusted_image_indices.append(adjusted_indices)
                cumulative_text_len += stacked_seq_len

                coords = pb["coords"]
                if coords.shape[0] > 0:
                    adjusted_coords_batch = coords.clone()
                    adjusted_coords_batch[:, 0] = coords[:, 0] + cumulative_segment_id
                    adjusted_coords.append(adjusted_coords_batch)
                    max_seg_in_batch = coords[:, 0].max().item() + 1
                    cumulative_segment_id += max_seg_in_batch
                else:
                    adjusted_coords.append(coords)

            result = {
                "feats": torch.cat([pb["feats"] for pb in packed_batches], dim=0),
                "coords": (torch.cat(adjusted_coords, dim=0) if adjusted_coords else torch.empty(0, 5)),
                "text_inputs": torch.stack(padded_text_inputs, dim=0),
                "text_targets": torch.stack(padded_text_targets, dim=0),
                "image_patch_indices": torch.cat(adjusted_image_indices, dim=0),
                "packed_sample_keys": [pb["packed_sample_keys"] for pb in packed_batches],
                "packed_source_urls": [pb["packed_source_urls"] for pb in packed_batches],
                "packed_dataset_names": [pb["packed_dataset_names"] for pb in packed_batches],
                "packed_image_token_counts_by_visual": [
                    pb["packed_image_token_counts_by_visual"] for pb in packed_batches
                ],
                "packed_image_token_block_counts_by_visual": [
                    pb["packed_image_token_block_counts_by_visual"] for pb in packed_batches
                ],
                "packed_image_token_block_prefixes_by_visual": [
                    pb["packed_image_token_block_prefixes_by_visual"] for pb in packed_batches
                ],
                "packed_visual_media_types": [pb["packed_visual_media_types"] for pb in packed_batches],
            }
            if output_segment_ids:
                result["segment_ids"] = torch.stack(padded_segment_ids, dim=0)
            if output_position_ids:
                result["position_ids"] = torch.stack(padded_position_ids, dim=0)

        if output_segment_ids:
            segment_lengths_by_row = [pb[PACKED_TEXT_SEGMENT_LENGTHS_KEY] for pb in packed_batches]
            result[PACKED_TEXT_SEGMENT_LENGTHS_KEY] = segment_lengths_by_row
            result[PACKED_TEXT_WORK_COUNTS_KEY] = _build_packed_text_work_counts(segment_lengths_by_row)
        else:
            result[PACKED_TEXT_WORK_COUNTS_KEY] = _build_standard_text_work_counts(
                result["text_inputs"],
                pad_token_id,
            )

        _validate_text_token_ids(
            text_inputs=result["text_inputs"],
            text_targets=result["text_targets"],
            text_vocab_size=text_vocab_size,
            packed_sample_keys=result["packed_sample_keys"],
            packed_source_urls=result["packed_source_urls"],
        )
        result["image_patch_indices"] = _validate_and_compact_image_patch_indices(
            text_inputs=result["text_inputs"],
            image_patch_indices=result["image_patch_indices"],
            vision_token_id=vision_token_id,
        )  # [N]

        stats_device = result["coords"].device if "coords" in result else None
        result.update(
            _build_collate_stats_tensor_dict(
                raw_samples=raw_sample_count,
                used_samples=len(used_samples),
                output_groups=len(packed_batches),
                device=stats_device,
            )
        )
        result.update(_build_sample_state_tensor_dict(raw_batch, device=stats_device))

        return result

    return collate_fn


# Convenience aliases
sparse_stack_collate_fn = get_sparse_stack_collate_fn(
    collate_keys=["text_inputs", "text_targets"],
    concat_keys=["feats", "coords"],
)


# ImageNet evaluation collate functions
# Note: labels are kept as a list since they may be strings
def get_imagenet_zeroshot_collate_fn(
    concat_keys: list[str] | None = None,
    max_seq_len: int = -1,
    include_keys: bool = False,
) -> Callable:
    """Get collate function for ImageNet zero-shot evaluation.

    Handles string labels (class names) by keeping them as a list.

    Args:
        concat_keys: Keys to concatenate (for sparse tensors). Default: ["feats", "coords"]
        max_seq_len: Maximum total sequence length. -1 means no limit.
        include_keys: Whether to preserve the WebDataset ``__key__`` sample identities.

    Returns:
        Collate function for PyTorch DataLoader.
    """
    if concat_keys is None:
        concat_keys = ["feats", "coords"]

    def collate_fn(batch: list[dict]) -> dict:
        """Collate function for ImageNet zero-shot evaluation.

        Args:
            batch: List of sample dictionaries with feats, coords, and label (string).

        Returns:
            Collated dictionary with concatenated tensors and list of labels.
        """
        raw_sample_count = len(batch)
        collated = {}

        # Limit batch size based on max_seq_len
        sample_idx = len(batch)
        if max_seq_len > 0:
            batch_token_len = 0
            for sample_idx, sample in enumerate(batch):
                batch_token_len += sample["coords"].shape[0]
                if batch_token_len > max_seq_len:
                    break
            if batch_token_len > max_seq_len:
                batch = batch[:sample_idx]

        if len(batch) == 0:
            return _build_collate_stats_tensor_dict(
                raw_samples=raw_sample_count,
                used_samples=0,
                output_groups=0,
            )

        # Handle labels - keep as list
        if "label" in batch[0]:
            collated["label"] = [sample["label"] for sample in batch]
        if include_keys:
            if any("__key__" not in sample for sample in batch):
                raise ValueError("ImageNet zero-shot key collation requires __key__ on every sample.")
            collated["__key__"] = [sample["__key__"] for sample in batch]

        # Concatenate sparse tensors
        for key in concat_keys:
            if key not in batch[0]:
                continue

            if key == "coords":
                # Prepend batch index as first column
                coords_list = []
                for sample_i, sample in enumerate(batch):
                    batch_indices = torch.full(
                        (sample[key].shape[0], 1),
                        sample_i,
                        dtype=sample[key].dtype,
                        device=sample[key].device,
                    )
                    coords_with_batch = torch.cat([batch_indices, sample[key]], dim=1)
                    coords_list.append(coords_with_batch)
                collated[key] = torch.cat(coords_list, dim=0)
            else:
                collated[key] = torch.cat([sample[key] for sample in batch], dim=0)

        stats_device = collated["coords"].device if "coords" in collated else None
        collated.update(
            _build_collate_stats_tensor_dict(
                raw_samples=raw_sample_count,
                used_samples=len(batch),
                output_groups=len(batch),
                device=stats_device,
            )
        )

        return collated

    return collate_fn


# ImageNet zeroshot collate that handles string labels
ImageNetZeroshotCollate = get_imagenet_zeroshot_collate_fn(
    concat_keys=["feats", "coords"],
)

ImageRecCollate = get_sparse_stack_collate_fn(
    collate_keys=[],
    concat_keys=["feats", "coords"],
)
