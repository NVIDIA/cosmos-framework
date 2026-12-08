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

from cosmos_framework.runtime.profiling.flops.qwen3_vl_legacy import (
    compute_qwen3vl_flops,
    format_flops,
)

if __name__ == "__main__":
    # Example usage with Qwen3-VL-2B configuration
    print("=" * 80)
    print("Qwen3-VL-2B FLOP Estimation")
    print("=" * 80)

    # Qwen3-VL-2B configuration (from actual model config)
    config_2b = {
        "num_text_layers": 28,
        "num_vision_layers": 27,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "vision_hidden_size": 1152,
        "vision_intermediate_size": 4304,
        "vision_num_heads": 16,
        "vocab_size": 151936,
        "head_dim": 128,
    }

    # Example input specifications (matching processor output format)
    # From processor: pixel_values.shape = [11008, 1536], image_grid_thw = [[1, 86, 128]]
    # num_patches = 1 * 86 * 128 = 11008
    # visual_tokens = num_patches // 4 = 2752
    total_tokens = 2048
    num_patches = 1024  # Example: 1 * 32 * 32 = 1024 patches
    visual_tokens = num_patches // 4  # 256 visual tokens after spatial merge

    result = compute_qwen3vl_flops(
        **config_2b,
        total_tokens=total_tokens,
        visual_tokens=visual_tokens,
        num_patches=num_patches,
    )

    print(f"\nInput specifications:")
    print(f"  Total tokens: {total_tokens}")
    print(f"  Visual tokens: {visual_tokens}")
    print(f"  Text tokens: {total_tokens - visual_tokens}")
    print(f"  Num patches: {num_patches}")
    print(f"  Spatial merge: 2x2 -> {num_patches} patches -> {visual_tokens} tokens")

    print(f"\nFLOPs breakdown:")
    print(f"  Vision encoder: {format_flops(result['vision_encoder_flops'])}")
    print(f"  Text decoder: {format_flops(result['text_decoder_flops'])}")
    print(f"  Embeddings: {format_flops(result['embedding_flops'])}")
    print(f"  LM head: {format_flops(result['lm_head_flops'])}")
    print(f"  {'=' * 50}")
    print(f"  Total: {format_flops(result['total_flops'])}")

    print(f"\nTotal FLOPs: {result['total_flops']:.2e}")
