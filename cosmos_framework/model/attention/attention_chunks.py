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

"""CPU plans for bounded varlen workspaces without splitting independent sequences."""


def plan_varlen_attention_chunks(
    lengths: list[int], max_padded_tokens: int
) -> tuple[tuple[int, int, int, int, int], ...]:
    """Bound sequence count times maximum length per attention call.

    Entries are (first_sequence, end_sequence, first_token, end_token, max_length).
    Preserve sequence order and boundaries, including any isolated padding tail.
    A single sequence longer than the budget stays intact.
    """
    if max_padded_tokens <= 0 or not lengths or any(length <= 0 for length in lengths):
        raise ValueError("Sequence lengths and the padded-token budget must be positive")
    chunks: list[tuple[int, int, int, int, int]] = []
    first_sequence = first_token = end_token = max_length = 0
    for sequence, length in enumerate(lengths):
        proposed_max = max(max_length, length)
        if sequence > first_sequence and (sequence - first_sequence + 1) * proposed_max > max_padded_tokens:
            chunks.append((first_sequence, sequence, first_token, end_token, max_length))
            first_sequence, first_token, max_length = sequence, end_token, 0
        end_token += length
        max_length = max(max_length, length)
    chunks.append((first_sequence, len(lengths), first_token, end_token, max_length))
    return tuple(chunks)


def validate_qwen3_vl_attention_chunk_budgets(
    model_type: str,
    attn_implementation: str,
    *,
    vision_max_padded_tokens: int = 0,
    decoder_max_padded_tokens: int = 0,
) -> None:
    """Keep the supported forced-FA4 reasoner recipe single-call without selecting a backend.

    The attention frontend reads COSMOS_ATTN_BACKENDS and owns GPU, head-dimension and
    package-version eligibility. This configuration check does not probe CUDA.
    """
    if model_type not in {"qwen3_vl", "qwen3_vl_moe"} or attn_implementation != "cosmos":
        return
    from cosmos_framework.model.attention.backends import BACKEND_CHECK_MAP

    from cosmos_framework.model.attention.support.environment import filter_attention_backends

    if filter_attention_backends(list(BACKEND_CHECK_MAP)) == ["flash4"] and (
        vision_max_padded_tokens != 0 or decoder_max_padded_tokens != 0
    ):
        raise ValueError(
            "COSMOS_ATTN_BACKENDS=flash4 requires attention chunking to be disabled. "
            "Set both vision and decoder max_padded_tokens budgets to 0 "
            "(one packed attention call per block)."
        )
