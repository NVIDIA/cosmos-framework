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

"""Compact, sample-aligned packing accounting; no sample-ID membership storage."""

import json
from typing import Any


def with_exposure_selection(sample: dict[str, Any], name: str) -> dict[str, Any]:
    """Prepend a configured choice without modifying a child's replayed sample.

    Mixture wrappers unwind from the innermost dataset outwards, so prepending
    preserves the full outer-to-inner selection path independently of row source.
    """
    return {**sample, "_exposure_selection": [name, *sample.get("_exposure_selection", [])]}


def exposure_record(sample: dict[str, Any], stream: str, tokens: int) -> str:
    """Preserve row provenance before a packer replaces the stream label."""
    source = sample.get("exposure_source") or sample.get("source_dataset_name") or sample.get("dataset_name")
    task = str(sample.get("task_family") or "")
    return json.dumps(
        [
            stream,
            str(source or f"stream:{stream}"),
            task if task != stream else "",
            int(tokens),
            sample.get("_exposure_selection", []),
        ]
    )


def merge_counts(destination: dict[str, list[int]], incoming: dict[str, list[int]]) -> None:
    """Merge sample exposures and packing tokens using integer arithmetic."""
    for key, (samples, tokens) in incoming.items():
        counts = destination.setdefault(key, [0, 0])
        counts[0] += samples
        counts[1] += tokens
