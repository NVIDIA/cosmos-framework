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
from torch.utils.data import Dataset
from transformers.models.auto.processing_auto import AutoProcessor

from cosmos_framework.contracts.training import IGNORE_INDEX


def create_dummy_data(processor, num_visual_tokens: int, total_tokens: int, batch_size: int) -> tuple[dict, int]:
    """
    Create dummy input data for benchmarking.

    Args:
        processor: Qwen3VL processor
        num_visual_tokens: Number of visual tokens (after spatial merge)
        total_tokens: Total sequence length
        batch_size: Batch size

    Returns:
        data_batch: Dictionary with model inputs
        num_patches: Number of patches per sample (before spatial merge)
                    Total patches in pixel_values = num_patches * batch_size
    """
    # num_patches = num_visual_tokens * 4 (spatial_merge_size=2, so 2x2=4)
    # This is per-sample patches
    num_patches = num_visual_tokens * 4
    text_tokens = total_tokens - num_visual_tokens

    # Token IDs (from Qwen3VL config)
    VISION_START_ID = 151652
    VISION_END_ID = 151653
    IMAGE_TOKEN_ID = 151655
    VIDEO_TOKEN_ID = 151656

    # Create dummy input_ids
    # Format: <|vision_start|> <|image_pad|> x num_visual_tokens <|vision_end|> [text tokens]
    # Use regular tokens (avoid special vision tokens in random generation)
    input_ids = torch.randint(1000, 50000, (batch_size, total_tokens), dtype=torch.long)  # [B,total_tokens]
    if num_visual_tokens > 0:
        # Set vision markers and image tokens
        # Position 0: vision_start
        # Positions 1 to num_visual_tokens: image tokens (exactly num_visual_tokens tokens)
        # Position num_visual_tokens+1: vision_end
        # Remaining positions: text tokens
        input_ids[:, 0] = VISION_START_ID
        input_ids[:, 1 : num_visual_tokens + 1] = IMAGE_TOKEN_ID
        input_ids[:, num_visual_tokens + 1] = VISION_END_ID
        # Text starts from position num_visual_tokens+2 onwards

        # Debug: count image tokens
        num_image_tokens = (input_ids == IMAGE_TOKEN_ID).sum().item()
        print(f"DEBUG: Set {num_visual_tokens} image tokens, counted {num_image_tokens} IMAGE_TOKEN_ID in input_ids")

    attention_mask = torch.ones((batch_size, total_tokens), dtype=torch.long)  # [B,total_tokens]

    # Create dummy pixel_values and grid_thw
    # For batch_size > 1, we need to create separate patches for each sample
    # pixel_values: [num_patches * batch_size, 1536] where 1536 = 3 * 2 * 16 * 16
    # image_grid_thw: [batch_size, 3] - one entry per sample

    # Calculate grid dimensions (t, h, w) such that t * h * w = num_patches
    # For simplicity: t=1, h=w=sqrt(num_patches)
    import math

    side_len = int(math.sqrt(num_patches))

    side_len = 32
    t = 1
    h = side_len
    w = num_patches // side_len

    # Create pixel_values for all batch samples (concatenated)
    pixel_values = torch.randn(num_patches * batch_size, 1536, dtype=torch.float16)  # [num_patches*B,1536]

    # Create image_grid_thw for all batch samples (each sample has same grid dimensions)
    image_grid_thw = torch.tensor([[t, h, w]] * batch_size, dtype=torch.long)  # [B,3]

    # Create token mask (labels mask)
    # Only compute loss on assistant/text tokens, not on vision tokens or markers
    token_mask = torch.zeros((batch_size, total_tokens), dtype=torch.bool)  # [B,total_tokens]
    if num_visual_tokens > 0:
        # Skip vision_start (pos 0), image tokens (1 to num_visual_tokens), vision_end (num_visual_tokens+1)
        # Assistant/text tokens start from position num_visual_tokens+2
        token_mask[:, num_visual_tokens + 2 :] = True
    else:
        # No visual tokens, all tokens can be used
        token_mask[:, :] = True

    data_batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "token_mask": token_mask,
    }
    labels = data_batch["input_ids"].clone()  # [B,total_tokens]
    labels[~token_mask] = IGNORE_INDEX
    data_batch["labels"] = labels
    # For collate_fn
    data_batch["pad_token_id"] = processor.pad_id  # noqa: F821
    data_batch["ignore_index"] = IGNORE_INDEX  # noqa: F821

    return data_batch, num_patches


class DummyQwenDataset(Dataset):
    def __init__(
        self,
        tokenizer: AutoProcessor,
        num_visual_tokens: int = 512,
        total_tokens: int = 2048,
        batch_size: int = 4,
    ):
        self.inputs, self.num_patches = create_dummy_data(tokenizer, num_visual_tokens, total_tokens, batch_size)
        self.inputs["collated"] = True
        self._sample_idx = 0
        self._all_tokens = [0]

    def __iter__(self):
        while True:
            yield self.inputs

    def __len__(self):
        return 100_000

    def __getitem__(self, idx):
        return self.inputs


if __name__ == "__main__":
    """
    PYTHONPATH=. python3 cosmos_framework/datasets/reasoner/dummy_data_qwen.py
    """
    from cosmos_framework.data.reasoner.processors.standalone.qwen3vl_processor import Qwen3VLProcessor

    processor = Qwen3VLProcessor("Qwen/Qwen3-VL-2B-Init")
    data, _ = create_dummy_data(processor, 512, 2048, 4)
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            print(k, v.shape)
        else:
            print(k, v)
