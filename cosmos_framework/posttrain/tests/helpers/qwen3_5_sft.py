# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Tiny dense/MoE Qwen3.5 configs and a Qwen-media in-memory SFT packer for fused-CE tests."""

from __future__ import annotations

from typing import Any

import torch
from transformers import Qwen3_5Config, Qwen3_5MoeConfig

from cosmos_framework.posttrain.tests.helpers.sft_objective import MemoryPacker


def tiny_qwen3_5_config(tied: bool = False) -> Qwen3_5Config:
    return Qwen3_5Config(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            layer_types=["linear_attention", "full_attention"],
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [2, 3, 3],
            },
            tie_word_embeddings=tied,
        ),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            in_channels=3,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=32,
            num_position_embeddings=16,
        ),
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
        tie_word_embeddings=tied,
    )


# One 2x2 patch grid of width in_channels * temporal_patch * patch^2 = 24 -> one merged image token.
IMAGE_TOKENS = [62, 60, 63]


def tiny_qwen3_5_moe_config() -> Qwen3_5MoeConfig:
    config = tiny_qwen3_5_config().to_dict()
    config.pop("model_type")
    text = config["text_config"]
    text.pop("model_type")
    text.pop("intermediate_size")
    text.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8, shared_expert_intermediate_size=8)
    return Qwen3_5MoeConfig(**config)


def image_media(seed: int) -> dict[str, torch.Tensor]:
    return {
        "pixel_values": torch.randn(4, 24, generator=torch.Generator().manual_seed(seed)),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
    }


class QwenPacker(MemoryPacker):
    """MemoryPacker whose media follow the Qwen3.5 processor layout (concatenated patches and grids)."""

    def sft_collate_fn(
        self, sub_batch: list[Any], computed_max_len: int, ignore_label_id: int = -100
    ) -> dict[str, Any]:
        batch = super().sft_collate_fn(sub_batch, computed_max_len, ignore_label_id)
        for key in ("pixel_values", "image_grid_thw"):
            values = batch.pop(key, None)
            if values:
                batch[key] = torch.cat(values)
        return batch
