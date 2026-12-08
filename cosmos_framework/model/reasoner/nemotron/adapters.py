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

from __future__ import annotations

from collections.abc import Callable

import torch


def _make_siglip2_position_embedding() -> Callable:
    import torch.nn.functional as F

    def get_position_embedding(self, grid_thw: torch.Tensor) -> torch.Tensor:
        positional_embedding = (
            self.embeddings.position_embedding.weight.reshape(
                self.embeddings.position_embedding_size, self.embeddings.position_embedding_size, -1
            )
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        total_tokens = int(torch.prod(grid_thw, dim=1).sum().item())
        embed_dim = self.embeddings.embed_dim
        resized_positional_embeddings = torch.empty(
            (total_tokens, embed_dim), dtype=positional_embedding.dtype, device=grid_thw.device
        )
        offset = 0
        for t, height, width in grid_thw:
            resized_embeddings = F.interpolate(
                positional_embedding,
                size=(height.cpu().item(), width.cpu().item()),
                mode="bilinear",
                align_corners=False,
                antialias=False,
            )
            resized_embeddings = resized_embeddings.reshape(embed_dim, -1).transpose(0, 1)
            num_spatial_tokens = height * width
            total_block_tokens = t * num_spatial_tokens
            resized_positional_embeddings[offset : offset + total_block_tokens] = resized_embeddings.repeat(t, 1)
            offset += total_block_tokens
        assert offset == resized_positional_embeddings.shape[0]
        return resized_positional_embeddings

    return get_position_embedding
