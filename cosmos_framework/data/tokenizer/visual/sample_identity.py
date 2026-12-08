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

"""Strict identities shared by tokenizer stateless augmentation domains."""

from __future__ import annotations

from typing import Any

STATELESS_SAMPLE_OCCURRENCE_IDENTITY_VERSION = "cosmos3_tokenizer_stateless_sample_occurrence_v2"

_URL_IDENTITY_FIELDS = ("root", "path", "dset_id")
_SAMPLE_META_INTEGER_FIELDS = (
    "sample_rank",
    "sample_worker_id",
    "sample_epoch",
    "sample_resume_anchor_epoch",
    "sample_resume_anchor_index",
    "sample_resume_anchor_sample_offset",
    "sample_index",
)


def stateless_sample_occurrence_identity(data_dict: dict[str, Any], *, context: str) -> tuple[Any, ...]:
    """Return the complete stable identity for one shuffled sample occurrence."""
    sample_key = data_dict.get("__key__")
    url = data_dict.get("__url__")
    if not isinstance(sample_key, str) or not sample_key:
        raise ValueError(f"{context} requires a non-empty string __key__.")
    if url is None:
        raise ValueError(f"{context} requires __url__ metadata.")

    url_identity: list[str] = []
    for field_name in _URL_IDENTITY_FIELDS:
        field_value = getattr(url, field_name, None)
        if not isinstance(field_value, str) or not field_value:
            raise ValueError(f"{context} requires a non-empty __url__.{field_name} string.")
        url_identity.append(field_value)

    sample_meta = getattr(url, "sample_meta", None)
    if sample_meta is None:
        raise ValueError(f"{context} requires __url__.sample_meta.")
    sample_stream_name = getattr(sample_meta, "sample_stream_name", None)
    if not isinstance(sample_stream_name, str) or not sample_stream_name:
        raise ValueError(f"{context} requires a non-empty sample_stream_name.")

    integer_identity: list[int] = []
    for field_name in _SAMPLE_META_INTEGER_FIELDS:
        field_value = getattr(sample_meta, field_name, None)
        if isinstance(field_value, bool) or not isinstance(field_value, int) or field_value < 0:
            raise ValueError(f"{context} requires nonnegative integer {field_name}, got {field_value!r}.")
        integer_identity.append(field_value)

    return (
        STATELESS_SAMPLE_OCCURRENCE_IDENTITY_VERSION,
        *url_identity,
        sample_key,
        sample_stream_name,
        *integer_identity,
    )
