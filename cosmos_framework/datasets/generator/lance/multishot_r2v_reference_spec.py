# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


from typing import NamedTuple

MULTISHOT_R2V_REFERENCE_CAPTION_KEY: str = "prompt"
MULTISHOT_R2V_REFERENCE_PICTURE_URIS_COLUMN: str = "picture_uris_json"


class R2VReferenceSnapshot(NamedTuple):
    """One snapshot table and the version and row count a run pins it to."""

    name: str
    lance_uri: str
    version: int
    num_rows: int


