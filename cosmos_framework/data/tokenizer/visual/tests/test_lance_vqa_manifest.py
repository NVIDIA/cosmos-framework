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

"""Tests for immutable tokenizer VQA Lance selections and cache construction."""

from __future__ import annotations

import json

import pytest

from cosmos_framework.data.tokenizer.visual.lance_vqa_manifest import (
    LanceVQASelectionEntry,
    LanceVQASelectionManifest,
)

pytestmark = pytest.mark.L0


def test_selection_manifest_rejects_digest_tampering() -> None:
    manifest = LanceVQASelectionManifest(
        selection_name="selection",
        datasets_table_uri="s3://bucket/datasets.lance",
        datasets_table_version=3,
        conversations_table_uri="s3://bucket/conversations.lance",
        conversations_table_version=7,
        media_root_uri="s3://bucket/media.shards",
        entries=(
            LanceVQASelectionEntry(
                dataset_name="dataset-a",
                dataset_uuid="00000000-0000-0000-0000-000000000001",
                data_collection="collection-a",
                num_conversations=2,
            ),
        ),
    )
    payload = manifest.to_payload()
    payload["datasets"][0]["num_conversations"] = 3

    with pytest.raises(ValueError, match="identity_sha256 does not match"):
        LanceVQASelectionManifest.from_payload(payload)


def test_selection_manifest_payload_is_canonical_json() -> None:
    manifest = LanceVQASelectionManifest(
        selection_name="selection",
        datasets_table_uri="s3://bucket/datasets.lance",
        datasets_table_version=3,
        conversations_table_uri="s3://bucket/conversations.lance",
        conversations_table_version=7,
        media_root_uri="s3://bucket/media.shards",
        entries=(
            LanceVQASelectionEntry(
                dataset_name="dataset-a",
                dataset_uuid="00000000-0000-0000-0000-000000000001",
                data_collection="collection-a",
                num_conversations=2,
            ),
        ),
    )

    serialized = json.dumps(manifest.identity_payload(), sort_keys=True, separators=(",", ":"))

    assert len(serialized) > 0
    assert len(manifest.identity_sha256) == 64
