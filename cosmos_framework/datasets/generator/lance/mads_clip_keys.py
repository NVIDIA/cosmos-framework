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

"""The one parser for the drive of a MADS clip.

A MADS row's ``source_sample_id`` ends in the WebDataset clip key, ``<shard>.tar:<drive>_<start_us>_<end_us>``,
and the drive is the clip key's prefix. Every drive exclusion (the radar held-out lists and the AV held-out list)
reads a drive through this module, so a held-out drive is the same string everywhere.
"""

from __future__ import annotations

import re

import pyarrow as pa
import pyarrow.compute as pc

# ``<drive>_<start_us>_<end_us>``: a drive id without underscores, then two integer timestamps.
CLIP_KEY_PATTERN = re.compile(r"([0-9A-Za-z-]+)_(\d+)_(\d+)")
# The same shape for Arrow: the clip key is whatever follows the last ':' of ``source_sample_id`` (or all of it).
_ARROW_SOURCE_SAMPLE_ID_REGEX = r"^(?:.*:)?(?P<drive_id>[0-9A-Za-z-]+)_[0-9]+_[0-9]+$"


def clip_key_of(source_sample_id: str) -> str:
    """The WebDataset clip key of a MADS row (``<shard>.tar:<drive>_<start_us>_<end_us>`` -> the part after the colon)."""
    return str(source_sample_id).rsplit(":", 1)[-1]


def drive_of(clip_key: str) -> str:
    """Drive UUID of a MADS clip key ``<drive_uuid>_<start_us>_<end_us>`` (as the WDS exclusion filters).

    Raises ``ValueError`` for any other shape: the drive exclusions are only as good as this parser, and a key it
    misread would be compared against the exclusion list as a wrong drive (and kept).
    """
    match = CLIP_KEY_PATTERN.fullmatch(clip_key)  # the whole key: no trailing newline or suffix
    if match is None:
        raise ValueError(f"Not a MADS clip key <drive>_<start_us>_<end_us>: {clip_key!r}")
    return match.group(1)


def drive_ids_of(source_sample_ids: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    """``drive_of(clip_key_of(id))`` for every ``source_sample_id``, with null where the id has no clip key."""
    parsed = pc.extract_regex(source_sample_ids, _ARROW_SOURCE_SAMPLE_ID_REGEX)
    return pc.struct_field(parsed, "drive_id")
