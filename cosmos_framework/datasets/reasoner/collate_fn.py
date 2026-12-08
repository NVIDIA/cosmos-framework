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

import torch
from torch.utils.data._utils.collate import default_collate


def custom_collate(batch):
    # batch is a list of dicts
    keys_processed = []
    special = {}
    regular = {}
    batch_size = len(batch)
    if "collated" in batch[0] and batch[0]["collated"]:
        # Skip collated batch
        return batch[0]

    # First assert all keys are 1D
    for key in ["input_ids", "token_mask", "attention_mask", "labels"]:
        assert all([item[key].ndim == 1 for item in batch]), f"Key {key} is not 1D"

    # max length over input_ids
    max_seq_length = max([item["input_ids"].shape[0] for item in batch])
    # Add extra length to make it divisible by 16, this is for FP8 support
    max_seq_length = (max_seq_length + 15) // 16 * 16

    if any("mm_token_type_ids" in item for item in batch):
        assert all("mm_token_type_ids" in item for item in batch), "mm_token_type_ids must be present for every sample"
        assert all(item["mm_token_type_ids"].ndim == 1 for item in batch), "mm_token_type_ids is not 1D"
        sequence_shapes = [(item["input_ids"].shape, item["mm_token_type_ids"].shape) for item in batch]
        assert all(input_shape == type_shape for input_shape, type_shape in sequence_shapes), (
            f"mm_token_type_ids must align with input_ids before collation; got {sequence_shapes}"
        )

    # pad for input_ids with pad_token_id
    for item in batch:
        item["input_ids"] = torch.cat(
            [
                item["input_ids"],
                torch.full((max_seq_length - item["input_ids"].shape[0],), item["pad_token_id"], dtype=torch.long),
            ]
        )  # [max_seq_length]
    regular["input_ids"] = torch.stack([item["input_ids"] for item in batch], dim=0)  # [B,max_seq_length]

    # pad for 'token_mask', 'attention_mask' with zeros
    for key in ["token_mask", "attention_mask"]:
        for item in batch:
            item[key] = torch.cat(
                [item[key], torch.full((max_seq_length - item[key].shape[0],), False, dtype=torch.bool)]
            )  # [max_seq_length]
        regular[key] = torch.stack([item[key] for item in batch], dim=0)  # [B,max_seq_length]

    if any("mm_token_type_ids" in item for item in batch):
        for item in batch:
            item["mm_token_type_ids"] = torch.cat(
                [
                    item["mm_token_type_ids"],
                    torch.zeros(max_seq_length - item["mm_token_type_ids"].shape[0], dtype=torch.long),
                ]
            )
        regular["mm_token_type_ids"] = torch.stack([item["mm_token_type_ids"] for item in batch], dim=0)

    # pad for 'labels' with ignore_index
    for item in batch:
        item["labels"] = torch.cat(
            [
                item["labels"],
                torch.full((max_seq_length - item["labels"].shape[0],), item["ignore_index"], dtype=torch.long),
            ]
        )  # [max_seq_length]
    regular["labels"] = torch.stack([item["labels"] for item in batch], dim=0)  # [B,max_seq_length]

    if any("raw_image" in item for item in batch):
        # Preserve per-sample, per-image boundaries because image sizes can differ.
        regular_raw_image: list[list[torch.Tensor]] = []
        for item in batch:
            raw_image = item.get("raw_image", [])
            if isinstance(raw_image, torch.Tensor):
                if raw_image.ndim == 3:
                    raw_image = raw_image[:, None]  # [3,1,H,W]
                raw_image = [
                    raw_image[:, image_idx : image_idx + 1] for image_idx in range(raw_image.shape[1])
                ]  # each: [3,1,H,W]
            regular_raw_image.append(raw_image)
        regular["raw_image"] = regular_raw_image

    if any("raw_video" in item for item in batch):
        # Preserve per-sample, per-video boundaries because video counts and sizes can differ.
        regular_raw_video: list[list[torch.Tensor]] = []
        for item in batch:
            raw_video = item.get("raw_video", [])
            if isinstance(raw_video, torch.Tensor):
                raw_video = [raw_video]
            regular_raw_video.append(raw_video)
        regular["raw_video"] = regular_raw_video

    all_keys = list(set([key for item in batch for key in item.keys()]))
    for key in all_keys:
        if key in regular:  # already collated
            continue
        if key in [
            "image_grid_thw",
            "video_grid_thw",
            "second_per_grid_ts",
            "pixel_values",
            "pixel_values_videos",
            "image_sizes",
        ]:
            special[key] = torch.cat([item[key] for item in batch if key in item], dim=0)  # [total_across_batch,...]
        elif key in ["second_per_grid_ts"]:
            # collect as-is (list instead of collating)
            list_of_tensor = [torch.tensor(item[key]) for item in batch if key in item]
            special[key] = torch.cat(list_of_tensor, dim=0)  # [total_across_batch]
        else:
            # let default_collate handle this key
            regular[key] = default_collate([item[key] for item in batch])

    # merge the dicts
    return {**regular, **special, "collated": True}
