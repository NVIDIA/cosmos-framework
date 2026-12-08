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

"""Prompt-format helpers shared by tokenizer VLM training and generation."""

DENSEVL_ADD_VISION_ID_PREFIX_BY_MEDIA_TYPE: dict[str, str] = {
    "image": "Picture",
    "video": "Video",
}


def densevl_add_vision_id_text(media_type: str, one_based_index: int) -> str:
    """Render the text DenseVL/Qwen emits for ``add_vision_id=True``."""
    normalized_media_type = str(media_type).strip().lower()
    prefix = DENSEVL_ADD_VISION_ID_PREFIX_BY_MEDIA_TYPE.get(normalized_media_type)
    if prefix is None:
        raise ValueError(
            f"Unsupported DenseVL add_vision_id media_type={media_type!r}; "
            f"expected one of {sorted(DENSEVL_ADD_VISION_ID_PREFIX_BY_MEDIA_TYPE)}."
        )
    if one_based_index < 1:
        raise ValueError(f"DenseVL add_vision_id index must be one-based and positive, got {one_based_index}.")
    return f"{prefix} {one_based_index}: "
