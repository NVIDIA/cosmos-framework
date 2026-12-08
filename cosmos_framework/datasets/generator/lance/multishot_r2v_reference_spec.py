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


from typing import NamedTuple

MULTISHOT_R2V_REFERENCE_CAPTION_KEY: str = "prompt"
MULTISHOT_R2V_REFERENCE_PICTURE_URIS_COLUMN: str = "picture_uris_json"


class R2VReferenceSnapshot(NamedTuple):
    """One snapshot table and the version and row count a run pins it to."""

    name: str
    lance_uri: str
    version: int
    num_rows: int


